//! MuMDIA CLI: one binary, one subcommand per stage (docs/01_overview_and_dataflow.md).
//! Every stage runs standalone on path-addressable inputs.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use mumdia::python;
use mumdia::stages;
use mumdia_core::config::Config;

/// Per-thread-arena allocator. The extraction accumulation allocates heavily inside
/// rayon workers and measured only ~1.07x parallel scaling under the Windows system
/// allocator's shared heap lock. Swapping the allocator changes no results.
#[cfg(not(feature = "dhat-heap"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Heap-profiling build (`--features dhat-heap`): dhat has to own the global allocator,
/// so mimalloc steps aside. Results are unchanged; speed is not, which is why this is a
/// build-time opt-in and not a flag.
#[cfg(feature = "dhat-heap")]
#[global_allocator]
static GLOBAL: dhat::Alloc = dhat::Alloc;

#[derive(Parser)]
#[command(name = "mumdia", version, about = "MuMDIA DIA search engine")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,

    /// Worker threads of the engine's thread pools. Default: every core.
    ///
    /// Sets the engine's rayon pool to N threads and the parquet codec pool to
    /// min(N, 8) threads, serial at N = 1 (docs/03_io_layer.md, "Parallel column
    /// codec"). The codec pool encodes and decodes artifacts for writer and loader
    /// threads that run beside the rayon pool, so up to N + min(N, 8) threads can be
    /// busy at once; add `MUMDIA_PARQUET_THREADS=1` to keep the parquet codec serial
    /// and the run near N threads. N is also forwarded to the Python sidecars as
    /// `MUMDIA_NN_THREADS` and `OMP_NUM_THREADS` unless those are already set.
    /// Without this there was no way to bound MuMDIA at all except the
    /// undocumented `RAYON_NUM_THREADS`, which the engine never read and which
    /// does not reach the sidecars; on a shared machine that made a run
    /// antisocial. Note the NN rescore worker measured FASTER on 8 threads than
    /// on 32 (docs/13_sidecars.md).
    #[arg(long, global = true, value_name = "N")]
    threads: Option<usize>,

    /// Log level: `error`, `warn`, `info` (default), `debug`, or `trace`. Accepts
    /// any `RUST_LOG` filter, so `mumdia=debug,extract=trace` also works.
    #[arg(long, global = true, value_name = "LEVEL")]
    log_level: Option<String>,

    /// More detail: `-v` for debug, `-vv` for trace. Overridden by --log-level.
    #[arg(short = 'v', long, global = true, action = clap::ArgAction::Count)]
    verbose: u8,

    /// Warnings and errors only. Overridden by --log-level.
    #[arg(short = 'q', long, global = true, conflicts_with = "verbose")]
    quiet: bool,

    /// Root of the engine's caches (FASTA-built libraries, DeepLC projections), or `off`.
    ///
    /// Wins over `MUMDIA_CACHE_DIR`, which wins over the per-user cache directory. A
    /// relative path is resolved against the working directory. A root that cannot be
    /// written switches the default caches off for the run with one warning
    /// (docs/14_build_test_deploy_gotchas.md, "Where MuMDIA writes").
    #[arg(long, global = true, value_name = "DIR")]
    cache_dir: Option<String>,

    /// Temporary directory of the engine and of every process it starts.
    ///
    /// Wins over `MUMDIA_TEMP_DIR`. It becomes `TMP`, `TEMP` and `TMPDIR` for the engine
    /// and its Python workers, and `MPLCONFIGDIR` goes under it unless set. Created if
    /// needed; one that cannot be written is an error. Default: the system's.
    #[arg(long, global = true, value_name = "DIR")]
    temp_dir: Option<String>,
}

impl Cli {
    /// The tracing filter these flags ask for, or `None` to leave `RUST_LOG` in
    /// charge. `--log-level` is explicit and wins; otherwise the counted `-v` and
    /// `-q` map onto levels.
    fn log_filter(&self) -> Option<String> {
        if let Some(l) = &self.log_level {
            return Some(l.clone());
        }
        match (self.quiet, self.verbose) {
            (true, _) => Some("warn".into()),
            (false, 0) => None,
            (false, 1) => Some("debug".into()),
            (false, _) => Some("trace".into()),
        }
    }
}

/// Apply `--threads` to the engine's own pool and to the sidecars.
///
/// Rayon's global pool can only be built once and only before first use, so this
/// runs before any subcommand. An existing environment variable is left alone: a
/// user who set `OMP_NUM_THREADS` for a reason should not have it silently
/// replaced.
fn apply_threads(threads: Option<usize>) -> Result<()> {
    let Some(n) = threads else { return Ok(()) };
    if n == 0 {
        anyhow::bail!("--threads must be >= 1");
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build_global()
        .map_err(|e| anyhow::anyhow!("cannot set --threads {n}: {e}"))?;
    // The parquet codec's own pool: min(n, 8) threads, none at `--threads 1`. It is a
    // second pool beside the global one, used from plain writer and loader threads while
    // the global pool works, so the two together can keep n + min(n, 8) threads busy.
    mumdia_io::codec::set_codec_threads(n);
    for var in ["MUMDIA_NN_THREADS", "OMP_NUM_THREADS"] {
        if std::env::var_os(var).is_none() {
            std::env::set_var(var, n.to_string());
        }
    }
    tracing::info!(threads = n, "threads: engine pool and sidecar hints set");
    Ok(())
}

#[derive(Subcommand)]
enum Cmd {
    /// Read an mzML run into the normalized spectra artifact set.
    Convert {
        /// An mzML, or a vendor file (Thermo `.raw`; Bruker/Agilent `.d`, SCIEX
        /// `.wiff`, Waters `.raw` through msconvert), which is converted to mzML first.
        #[arg(long)]
        mzml: String,
        #[arg(long)]
        out_dir: String,
        /// Configuration file. Only `convert.*` is read here, and it is read at all
        /// so that `convert.thermo_raw_parser` can be set for a standalone convert
        /// rather than only through `MUMDIA_THERMO_PARSER`.
        #[arg(long)]
        config: Option<String>,
        /// Limit spectra read (0 = all), for fast iteration.
        #[arg(long, default_value_t = 0)]
        max_spectra: usize,
        /// Keep at most this many MS2 peaks in the normalized artifact (0 = all).
        ///
        /// This is an irreversible conversion-time cap that also affects extraction,
        /// features, and quantification. Use `search_seed.top_n_peaks` for a
        /// seed-only limit.
        #[arg(long, default_value_t = 0)]
        top_peaks_ms2: usize,
        /// Keep at most this many MS1 peaks per scan (0 = all).
        #[arg(long, default_value_t = 0)]
        top_peaks_ms1: usize,
    },
    /// Tryptic or non-specific digest (`digest.enzyme`) + decoy pairing -> peptides.parquet.
    Digest {
        #[arg(long)]
        fasta: String,
        #[arg(long)]
        out: String,
        #[arg(long)]
        config: Option<String>,
    },
    /// Fixed+variable modification and charge enumeration -> peptidoforms.parquet.
    Peptidoforms {
        #[arg(long)]
        peptides: String,
        #[arg(long)]
        out: String,
        #[arg(long)]
        config: Option<String>,
    },
    /// Spectral library: b/y m/z + predicted intensity + iRT -> fragment_library.
    PredictFrag {
        #[arg(long)]
        peptidoforms: String,
        #[arg(long)]
        out_precursors: String,
        #[arg(long)]
        out_fragments: String,
        /// Working directory for sidecar request/response files.
        #[arg(long, default_value = "sidecar_work")]
        work_dir: String,
        #[arg(long)]
        config: Option<String>,
    },
    /// Sequence-tag prescan: keep only modification-bearing candidates whose anchored trimers are
    /// observed in this run -> prescan_survivors.parquet. Label-blind by construction, so it
    /// prunes search space without touching target-decoy exchangeability.
    Prescan {
        #[arg(long)]
        ms2: String,
        #[arg(long)]
        isolation_windows: String,
        #[arg(long)]
        lib_precursors: String,
        /// Per-candidate RT bounds (candidate_id, rt_lo, rt_hi); a run_windows-shaped table.
        #[arg(long)]
        run_windows: String,
        #[arg(long)]
        out: String,
        #[arg(long)]
        config: Option<String>,
    },
    /// Fragment-rarity prescreen: score every candidate on its own window's spectra and keep
    /// those above a label-blind calibration quantile -> survivors in the prescan_survivors
    /// contract, for `extract --restrict-candidates` (docs/34_prescreen.md).
    Prescreen {
        #[arg(long)]
        ms2: String,
        #[arg(long)]
        lib_precursors: String,
        /// Per-candidate RT bounds (candidate_id, rt_lo, rt_hi). Omitted: whole gradient.
        #[arg(long)]
        run_windows: Option<String>,
        #[arg(long)]
        out: String,
        #[arg(long)]
        config: Option<String>,
        /// Override `prescreen.preset` (sensitive, balanced, stringent, aggressive, custom).
        #[arg(long)]
        preset: Option<String>,
        /// Override `prescreen.target` (implies preset custom).
        #[arg(long)]
        target: Option<f64>,
        /// Also write `<out>.scores.parquet`.
        #[arg(long)]
        write_scores: bool,
        /// The database-free tag prefilter only: keep the candidates with an observed trimer
        /// in their isolation window (no fragment score; pass no --run-windows for the
        /// retention-time-free prefilter).
        #[arg(long)]
        tags_only: bool,
    },
    /// Native broad DIA seed search over the fragment index -> seed_psms.parquet.
    SearchSeed {
        #[arg(long)]
        ms2: String,
        #[arg(long)]
        lib_precursors: String,
        #[arg(long)]
        lib_fragments: String,
        #[arg(long)]
        out: String,
        #[arg(long)]
        config: Option<String>,
    },
    /// Per-run RT calibration + windows -> run_windows.parquet, cal.json.
    RtImTrain {
        #[arg(long)]
        seed_psms: String,
        #[arg(long)]
        lib_precursors: String,
        #[arg(long)]
        out_windows: String,
        #[arg(long)]
        out_cal: String,
        #[arg(long)]
        config: Option<String>,
    },
    /// Subset a library to a set of candidates (a first pass's survivors, or prescan's),
    /// renumbered to the contiguous 0..n the fragment index requires.
    SubLibrary {
        #[arg(long)]
        lib_precursors: String,
        #[arg(long)]
        lib_fragments: String,
        /// Parquet with a `candidate_id` column: the candidates to keep. Order and
        /// duplicates do not matter.
        #[arg(long)]
        survivors: String,
        #[arg(long)]
        out_precursors: String,
        #[arg(long)]
        out_fragments: String,
        /// Keep exactly the listed candidates instead of unioning the decision over
        /// `peptidoform_id`. In an imported library a target and its decoy share that id, so
        /// the default keeps pairs together; a FASTA-built library gives each decoy its own
        /// id and is refused by the default. This breaks pairing unless the list is already
        /// pair-complete.
        #[arg(long, default_value_t = false)]
        no_pair_link: bool,
        #[arg(long)]
        config: Option<String>,
    },
    /// Targeted 3D extraction (peak-major cascade) -> psms_extracted, chromatograms.
    Extract {
        #[arg(long)]
        ms2: String,
        #[arg(long)]
        lib_precursors: String,
        #[arg(long)]
        lib_fragments: String,
        #[arg(long)]
        run_windows: String,
        /// Optional MS1 spectra for isotope-envelope features.
        #[arg(long)]
        ms1: Option<String>,
        /// Optional mass recalibration json (search-seed <seed>.masscal.json). With --ms1 and
        /// extract.ms1_calibrate, the MS1 offset is learned from the <seed> table beside it,
        /// as `run` does.
        #[arg(long)]
        mass_cal: Option<String>,
        #[arg(long)]
        out_psms: String,
        #[arg(long)]
        out_chromatograms: String,
        /// Optional candidate allowlist (a prior run's psms.parquet): restrict
        /// extraction to these candidate_ids. For "gate first, then compete" -
        /// re-extract with a peak_claim strategy over only the gate-accepted
        /// survivors, keeping the two-pass profile map small.
        #[arg(long)]
        restrict_candidates: Option<String>,
        /// The library row that `--lib-precursors` row 0 came from, when that table is one
        /// isolation-window band of a larger library (`groups.window_groups` writes such
        /// bands, with ids rebased to `0..n`). The band's fragments are then read from the
        /// shared `--lib-fragments` table by that id range, selectively when the table is
        /// sorted by `candidate_id`, so a band needs no fragment table of its own.
        #[arg(long)]
        fragment_offset: Option<u32>,
        /// The run's `cal.json` with its Q1 calibration (`rt_im_train.q1_calibrate`), which
        /// `extract.q1_fragments` decides with and `features.q1_deconvolved`
        /// reads its tolerance from.
        #[arg(long)]
        q1_cal: Option<String>,
        #[arg(long)]
        config: Option<String>,
    },
    /// Rebuild a diaPASEF run's chromatograms from the raw timsTOF events, and patch its
    /// psms_extracted (docs/35_diapasef.md section 6). `run` and `run-experiment` do this
    /// after extract under `retrace.enabled`; standalone it takes the same inputs by path.
    /// The configuration's `retrace` section applies, `enabled` aside.
    Retrace {
        /// The diaPASEF `.d` the spectra were converted from.
        #[arg(long)]
        raw: String,
        /// Extract's chromatograms (the centroid traces), with their per-point 1/K0.
        #[arg(long)]
        chromatograms: String,
        /// Extract's psms_extracted; under `retrace.repick` its `.peaks.parquet` sidecar
        /// must sit beside it.
        #[arg(long)]
        psms_extracted: String,
        #[arg(long)]
        run_windows: String,
        #[arg(long)]
        lib_precursors: String,
        /// Optional mass recalibration json (search-seed <seed>.masscal.json).
        #[arg(long)]
        mass_cal: Option<String>,
        /// The rebuilt chromatograms.
        #[arg(long)]
        out: String,
        /// Where the patched psms_extracted goes; default: patch --psms-extracted in place.
        #[arg(long)]
        out_psms: Option<String>,
        #[arg(long)]
        config: Option<String>,
    },
    /// Site probabilities of a localised modification on one run's scored rows
    /// (experimental; docs/36_ptm_localisation.md) -> localisation.parquet; with
    /// --experiment-dir, on every run of a finished run-experiment at one temperature, and
    /// the runs combined -> localisation_experiment.parquet. Reporting only: nothing upstream
    /// changes.
    Localise {
        /// One run's scored table: a run's psms_scored.parquet, or a run's scored.parquet
        /// of a run-experiment.
        #[arg(long, required_unless_present = "experiment_dir")]
        psms_scored: Option<String>,
        /// That run's spectra_ms2.parquet.
        #[arg(long, required_unless_present = "experiment_dir")]
        spectra_ms2: Option<String>,
        /// The run's search-seed masscal.json (fragment mass offset and tolerance).
        #[arg(long)]
        mass_cal: Option<String>,
        /// The psms_extracted.parquet the scored rows came from: each row's apex 1/K0 on
        /// spectra with ion mobility. Without it the 1/K0 is read from the spectra.
        #[arg(long)]
        psms_extracted: Option<String>,
        /// Keep only the rows of this source; required when the table holds several runs.
        #[arg(long)]
        source: Option<u32>,
        /// The search's FASTA: which peptides start a protein, for a modification whose
        /// N-terminal rule is protein_n_term. Without it a peptide's N-terminus is a
        /// placement only when the table carries the modification there.
        #[arg(long)]
        fasta: Option<String>,
        #[arg(long, required_unless_present = "experiment_dir")]
        out: Option<String>,
        /// A finished run-experiment directory: localise each of its runs (the inputs named
        /// by experiment_manifest.json and the run directories) and combine them. Written in
        /// place, and recorded in the manifest for `mumdia report --experiment-dir`, unless
        /// --out-dir is given.
        #[arg(
            long,
            conflicts_with_all = ["psms_scored", "spectra_ms2", "mass_cal", "psms_extracted", "source", "out"]
        )]
        experiment_dir: Option<String>,
        /// With --experiment-dir: write <run>/localisation.parquet and
        /// localisation_experiment.parquet here instead, and leave the experiment untouched.
        #[arg(long, requires = "experiment_dir")]
        out_dir: Option<String>,
        /// With --experiment-dir and --out-dir: only these sources (comma-separated run
        /// indices). A subset is never written into the experiment.
        #[arg(long, requires = "out_dir", value_delimiter = ',')]
        sources: Vec<u32>,
        #[arg(long)]
        config: Option<String>,
    },
    /// The 1/K0 profile (mobilogram) of candidates' fragment and MS1 ions, read from the
    /// raw events of a diaPASEF `.d` (docs/35_diapasef.md section 17). Read-only.
    ///
    /// Per candidate: the MS2 frames whose quad slots isolate the precursor (the frame
    /// nearest the apex RT and `--frames` such frames either side) and the MS1 frames
    /// nearest the same RT. Per ion (the chromatogram's predicted fragments and MS1
    /// isotopes), the raw intensity is binned in 1/K0 over the scans of those slots, at the
    /// run's fragment mass offset and tolerance and `extract.prec_tol_ppm` for MS1. Prints
    /// JSON on stdout, or writes a long parquet table (or JSON) with `--out`.
    Mobilogram {
        /// The run directory: psms_extracted, chromatograms, run_windows and the seed's
        /// masscal are read from it, and the `.d` is the one its spectra report names. A
        /// second-pass run directory takes the spectra of its first pass.
        #[arg(long)]
        run_dir: Option<String>,
        /// Candidate ids (`candidate_id`), one or more.
        #[arg(long = "candidate", value_name = "ID", num_args = 1.., required = true)]
        candidates: Vec<u32>,
        /// Print JSON on stdout (the default without --out).
        #[arg(long, conflicts_with = "out")]
        json: bool,
        /// Write the profiles to this file instead: `.json` as printed, anything else as a
        /// parquet table with one row per candidate, ion, frame and non-zero bin.
        #[arg(long)]
        out: Option<String>,
        /// Frames either side of the centre frame, per MS level (0: the centre frame only).
        #[arg(long, default_value_t = mumdia::stages::mobilogram::DEFAULT_FRAMES)]
        frames: usize,
        /// Bin width in 1/K0 (V s cm^-2).
        #[arg(long, default_value_t = mumdia::stages::mobilogram::DEFAULT_BIN)]
        bin: f64,
        /// The psms_extracted row of each candidate (`peak_rank`; 0 is extract's apex).
        #[arg(long, default_value_t = 0)]
        peak_rank: i32,
        /// Centre the frames on this retention time (s) instead of each candidate's apex.
        #[arg(long)]
        rt: Option<f64>,
        /// The diaPASEF `.d`; default: the one the run's spectra report names.
        #[arg(long)]
        raw: Option<String>,
        /// Override `<run-dir>/psms_extracted.parquet`.
        #[arg(long)]
        psms_extracted: Option<String>,
        /// Override `<run-dir>/chromatograms.parquet`.
        #[arg(long)]
        chromatograms: Option<String>,
        /// Override `<run-dir>/run_windows.parquet`.
        #[arg(long)]
        run_windows: Option<String>,
        /// Override `<run-dir>/seed_psms.parquet.masscal.json`.
        #[arg(long)]
        mass_cal: Option<String>,
        /// Configuration for `extract.prec_tol_ppm` and the fallback fragment tolerance;
        /// default: the one the run's manifest recorded.
        #[arg(long)]
        config: Option<String>,
    },
    /// Compute the minimal feature set -> features.parquet + PIN.
    Features {
        #[arg(long)]
        psms_extracted: String,
        #[arg(long)]
        chromatograms: String,
        /// Optional seed_psms for search-engine corroboration features.
        #[arg(long)]
        seed_psms: Option<String>,
        #[arg(long)]
        out: String,
        #[arg(long)]
        out_pin: String,
        /// The run's `cal.json` with its Q1 calibration, whose per-fragment decision
        /// tolerances `features.q1_consistency` reads the Q1 decisions against.
        #[arg(long)]
        q1_cal: Option<String>,
        #[arg(long)]
        config: Option<String>,
    },
    /// Pool a grouped run's band artifacts into the run-level tables.
    ///
    /// `run` does this itself at the end of a grouped search (`groups.window_groups`).
    /// Standalone it is for the case where the search finished and the run did not: the
    /// band directories hold everything, and pooling them is a byte copy of their parquet
    /// row groups, so a killed run costs a pool rather than a re-search.
    Pool {
        /// The run's `groups/` directory, holding the `gNN/` band directories.
        #[arg(long)]
        groups_dir: String,
        /// Where the pooled tables go. Default: the parent of `--groups-dir`, which is
        /// where a run writes them.
        #[arg(long)]
        out_dir: Option<String>,
        /// Also pool `psms_extracted`, which only the candidate audit reads.
        #[arg(long)]
        psms: bool,
    },
    /// Keep the best candidate per competition group -> psms_competed.parquet.
    Compete {
        #[arg(long)]
        features: String,
        #[arg(long)]
        out: String,
        #[arg(long)]
        config: Option<String>,
    },
    /// Rescore + native target-decoy q-values -> psms_scored.parquet.
    Rescore {
        /// One or more competed feature tables.
        #[arg(long, num_args = 1..)]
        competed: Vec<String>,
        #[arg(long)]
        out: String,
        /// Directory for a sidecar classifier's files: the feature handoff, the fold keys,
        /// the worker's output and its streaming memmap. Default: `MUMDIA_SIDECAR_DIR`
        /// when set, else `sidecar_work` in the current directory. The files are removed
        /// once the scores are read back, unless `MUMDIA_KEEP_HANDOFF=1`.
        #[arg(long)]
        work_dir: Option<String>,
        #[arg(long)]
        config: Option<String>,
        /// Library fragments for shadow demotion (`rescore.shadow_min_shared`).
        #[arg(long)]
        lib_fragments: Option<String>,
        /// `isolation_windows.parquet` of each input run, in source order, for shadow
        /// demotion.
        #[arg(long, num_args = 1..)]
        isolation_windows: Vec<String>,
        /// `psms_extracted.parquet` of each input run, in source order, for the 1/K0 term
        /// of shadow demotion (`rescore.shadow_im_tolerance`).
        #[arg(long, num_args = 1..)]
        psms_extracted: Vec<String>,
    },
    /// Quantify identified peptides + roll up to protein groups.
    Quant {
        #[arg(long)]
        psms_scored: String,
        /// The run's chromatogram table, or a grouped run's band tables in band order
        /// (`groups/gNN/chromatograms.parquet`) when it did not pool them.
        #[arg(long, num_args = 1.., required = true)]
        chromatograms: Vec<String>,
        /// A grouped run's `groups/overlap_losers.parquet`: the candidates each band table
        /// does not contribute, because the pool's overlap dedup gave them to another
        /// band. Its `band` column indexes the `--chromatograms` list, which must be the
        /// band tables the file names, in its order (a mismatch is refused).
        #[arg(long)]
        overlap_losers: Option<String>,
        #[arg(long)]
        out_peptide: String,
        #[arg(long)]
        out_protein: String,
        /// Optional per-fragment area export (for ion-level directLFQ).
        #[arg(long)]
        out_fragment: Option<String>,
        /// Optional per-candidate peak-window diagnostic (candidate_id, lo_rt, hi_rt, width_s).
        #[arg(long)]
        out_peak_bounds: Option<String>,
        /// Optional account of the fragments behind every quantity (quant_fragments v1: per
        /// fragment its area, whether the rule selected it, its weight, rank and
        /// background). `run` and `run-experiment` write it under `quant.fragment_detail`.
        #[arg(long)]
        out_quant_fragments: Option<String>,
        /// Write the cross-run export into `--out-fragment` (fragment_quant v5: the zero-area
        /// rows and the columns the cross-run fit reads; v6 under `quant.fragment_selection =
        /// pattern_fit` or `pattern_profile`, with the pattern columns). The first pass of the
        /// cross-run step; `run-experiment` runs it by itself.
        #[arg(long, requires = "out_fragment")]
        export_cross_run: bool,
        /// The second pass of the cross-run step: the first-pass `--out-fragment` tables of
        /// every run of the experiment, written with `--export-cross-run`, in run order. The
        /// fit follows `quant.fragment_selection = cross_run`, `pattern_fit` or
        /// `pattern_profile`, `quant.baseline_source = experiment` and
        /// `quant.fixed_scan_halfwidth_scale`. Without it those keys fall back to the per-run
        /// quant.
        #[arg(long, num_args = 1..)]
        cross_run_from: Vec<String>,
        /// The tables the pattern dispersion of `--cross-run-from` is fitted on instead: the
        /// background-subtracted exports of every run (`--export-cross-run` with
        /// `--cross-run-from` the first-pass tables), in run order. `run-experiment` fits the
        /// background on the first-pass tables and the dispersion on these, which this
        /// reproduces; without it both come from `--cross-run-from`. Needs a pattern rule.
        #[arg(long, num_args = 1.., requires = "cross_run_from")]
        cross_run_pattern_from: Vec<String>,
        /// `quant.q1_fragments`: the run's psms_extracted v6 (`extract.q1_fragments`), whose
        /// per-fragment Q1 decisions select the fragments and whose report records the Q1
        /// model. Required with the key on, read only then.
        #[arg(long)]
        psms_extracted: Option<String>,
        /// `quant.q1_fragments` / `quant.q1_cycle_halfwidth`: the run's spectra_ms2 (v3 records
        /// the Q1 step and cycle of every sample). Required with either key on, read only then.
        #[arg(long)]
        spectra_ms2: Option<String>,
        #[arg(long)]
        config: Option<String>,
    },
    /// Combine per-run quant tables into a protein-by-run matrix (cross-run LFQ).
    QuantLfq {
        /// One per-run table per run: peptide_quant.parquet for maxlfq,
        /// fragment_quant.parquet for directlfq.
        #[arg(long, num_args = 1..)]
        inputs: Vec<String>,
        /// `maxlfq` (peptide-level) or `directlfq` (ion/fragment-level).
        #[arg(long, default_value = "maxlfq")]
        method: String,
        /// Cross-run normalization: `median_ratio` (default), `median`, or `none`.
        #[arg(long, default_value = "median_ratio")]
        normalize: String,
        /// The intensity column of the inputs: `quantity` (default), or
        /// `quantity_normalised` of `quant-normalise` tables (then with `--normalize none`).
        #[arg(long, default_value = "quantity")]
        quantity_column: String,
        /// The condition of each input, one per --inputs entry in the same order: the size
        /// factors are then estimated within each condition's runs
        /// (`quant.normalisation_scope = condition`). Omitted, over every input.
        #[arg(long)]
        condition: Vec<String>,
        /// Also write each input's size factor as a tab-separated table (run, condition,
        /// size_factor, n_features), the `lfq_size_factors.tsv` of `run-experiment`.
        #[arg(long)]
        size_factors_out: Option<String>,
        #[arg(long)]
        out: String,
    },
    /// Cross-run normalisation of per-run precursor quantities -> peptide_quant_normalised
    ///
    /// `quant.normalisation`, docs/12 "Cross-run normalisation": per run and retention-time
    /// bin, the median log2 deviation of a stable set of ions (`stable_set`). Writes one
    /// `peptide_quant_normalised` table per input and the fitted shifts. The estimator
    /// setting is `quant.normalisation_rank` of `--config`; the method is `stable_set` also
    /// when `quant.normalisation` is `off`, since running this subcommand is the request.
    QuantNormalise {
        /// One `peptide_quant.parquet` per run, in run order.
        #[arg(long, num_args = 1.., required = true)]
        inputs: Vec<String>,
        /// One output table per input, in the same order.
        #[arg(long, num_args = 1.., required = true)]
        outputs: Vec<String>,
        /// The shifts table (`quant_normalisation.parquet`).
        #[arg(long)]
        shifts_out: String,
        #[arg(long)]
        config: Option<String>,
    },
    /// Orchestrate the full pipeline on one run and write a manifest. Given several
    /// --mzml, the files are searched as ONE pooled experiment (`run-experiment`:
    /// one combined rescore, per-run quant, cross-run LFQ), which is the default
    /// treatment of a multi-file input; use `run-experiment` directly for run names.
    Run {
        /// FASTA to digest into the library. Omit when supplying a prebuilt
        /// library via --lib-precursors + --lib-fragments (library-input mode).
        #[arg(long)]
        fasta: Option<String>,
        /// Spectra file. Repeat the flag for several files; they are then rescored
        /// together as one experiment rather than searched separately.
        #[arg(long, required = true)]
        mzml: Vec<String>,
        /// With several --mzml: the condition of each run, one per --mzml in the same
        /// order, as `run-experiment --condition`.
        #[arg(long)]
        condition: Vec<String>,
        #[arg(long)]
        out_dir: String,
        /// Library-input mode: consume a prebuilt precursor library (e.g. an
        /// imported DIA-NN speclib) instead of digesting --fasta. Requires
        /// --lib-fragments; skips digest/peptidoforms/predict-frag.
        #[arg(long)]
        lib_precursors: Option<String>,
        /// Prebuilt fragment library paired with --lib-precursors.
        #[arg(long)]
        lib_fragments: Option<String>,
        /// The library's protein annotations (accessions, entry names, genes), which fill the
        /// `protein_ids`, `protein_names` and `genes` columns of the TSVs: a protein
        /// annotation table, or a library precursor table that carries those columns.
        /// Default: the columns of --lib-precursors, else the `protein_annotations.parquet`
        /// beside it; without either the columns are empty, with a warning. A FASTA search
        /// writes its own.
        #[arg(long)]
        lib_annotations: Option<String>,
        #[arg(long)]
        config: Option<String>,
        /// Named tuning preset applied on top of --config/defaults. "dia" = the
        /// validated DIA preset (Extended features, rolling-window apex, RT prior).
        #[arg(long)]
        profile: Option<String>,
        #[arg(long, default_value_t = 0)]
        max_spectra: usize,
        /// Irreversible conversion-time MS2 cap (0 = all). Seed-only peak limiting
        /// is configured by `search_seed.top_n_peaks`.
        #[arg(long, default_value_t = 0)]
        top_peaks_ms2: usize,
        /// What the finished output directory keeps: `all` (everything), `viewer` (the
        /// results, the evidence tables and the converted spectra) or `results`; overrides
        /// `output.retain` (docs/01, "Output retention").
        #[arg(long, value_enum)]
        retain: Option<RetainArg>,
    },
    /// Experiment-wide orchestrator: run the per-file search chain over N runs,
    /// then one combined rescore, optional rescuable MBR transfer, per-run quant,
    /// and cross-run LFQ. Pass --mzml once per run (>= 2).
    RunExperiment {
        #[arg(long)]
        fasta: Option<String>,
        /// One per run; repeat the flag (>= 2 runs). May be left out when --sample-sheet
        /// lists the inputs.
        #[arg(long, required_unless_present = "sample_sheet")]
        mzml: Vec<String>,
        /// Optional per-run labels / subdir names, one per --mzml in the same order. Default:
        /// the input file names without their extensions, sanitised to portable directory
        /// names (`experiment.run_naming = "index"` gives r0..rN-1).
        #[arg(long)]
        run_names: Vec<String>,
        /// The condition of each run, one per --mzml in the same order. Read by
        /// `quant.normalisation_scope = condition`, which estimates the cross-run size
        /// factors within each condition; recorded in the manifest under every scope.
        /// Wins over --sample-sheet and `experiment.conditions`.
        #[arg(long)]
        condition: Vec<String>,
        /// A tab-separated sample sheet with a header: `file` (required; relative to the
        /// sheet's folder), `name` and `condition` (optional). Without --mzml it lists the
        /// inputs; with --mzml it names and labels them, matched by path or file name.
        #[arg(long)]
        sample_sheet: Option<String>,
        #[arg(long)]
        out_dir: String,
        #[arg(long)]
        lib_precursors: Option<String>,
        #[arg(long)]
        lib_fragments: Option<String>,
        /// As `run --lib-annotations`.
        #[arg(long)]
        lib_annotations: Option<String>,
        #[arg(long)]
        config: Option<String>,
        #[arg(long)]
        profile: Option<String>,
        #[arg(long, default_value_t = 0)]
        max_spectra: usize,
        #[arg(long, default_value_t = 0)]
        top_peaks_ms2: usize,
        /// What the finished output directory keeps: `all` (everything), `viewer` (the
        /// results, the evidence tables and the converted spectra) or `results`; overrides
        /// `output.retain` (docs/01, "Output retention").
        #[arg(long, value_enum)]
        retain: Option<RetainArg>,
    },
    /// Build the spectral library of a FASTA search without spectra: digest ->
    /// peptidoforms -> predict-frag, restored from or stored into
    /// `predict_frag.library_cache` under the key a `run --fasta` uses. Writes the two
    /// library tables, manifest.json and library.json (counts, models, cache key and the
    /// commands that search with it) into --out-dir.
    BuildLibrary {
        /// FASTA to digest into the library.
        #[arg(long)]
        fasta: String,
        #[arg(long)]
        out_dir: String,
        #[arg(long)]
        config: Option<String>,
        /// Named tuning preset applied on top of --config/defaults, as for `run`.
        #[arg(long)]
        profile: Option<String>,
        /// `on` builds the library for spectra with ion mobility (a timsTOF diaPASEF .d),
        /// so `predict_frag.im_predictor = auto` predicts 1/K0 and a search of such
        /// spectra finds the library in the cache; `off` for every other acquisition.
        #[arg(long, value_enum, default_value_t = OnOff::Off)]
        ion_mobility: OnOff,
    },
    /// Print schema, head sample, and row count for any artifact.
    Inspect { artifact: String },
    /// Peaks per MS2 spectrum for an mzML or a diaPASEF `.d`, as JSON: percentiles plus
    /// what each candidate `--top-peaks-ms2` cap would discard.
    ///
    /// The pre-flight for a decision the documentation says must be made per
    /// acquisition. Reading it before setting a cap is the difference between
    /// bounding peak volume and deleting fragment evidence from most spectra. A diaPASEF
    /// `.d` is counted after the native reader's centroiding, which is what `convert`
    /// writes for it.
    ///
    /// For an mzML the `isolation` block says how `convert` reads the MS2 isolation windows
    /// of the spectra counted: with offsets, without isolation, or a target and no offsets.
    /// A file of the last kind needs a half-width (`convert_refuses`). A scanning quadrupole
    /// of that kind (`scanning_quadrupole`: SCIEX ZT Scan DIA) is the one input `run`,
    /// `run-experiment` and `convert` read with the half-width the block suggests unless
    /// `convert.isolation_half_width` is set, and search with the ZT Scan analysis; any other
    /// file of that kind is refused without the key (docs/37_ztscan.md).
    PeakCensus {
        #[arg(long)]
        mzml: String,
        /// Stop after this many spectra from the head of the file (0 = all); for a
        /// diaPASEF `.d`, this many frames.
        #[arg(long, default_value_t = 0)]
        max_spectra: usize,
        /// Configuration file, read for `convert.*` so a vendor file can be converted
        /// the same way `run` converts it.
        #[arg(long)]
        config: Option<String>,
    },
    /// Candidate audit: reconstruct per-candidate stage flags + earliest rejection
    /// reason across the artifact chain and write candidate_audit.parquet
    /// (sensitivity program, P0.3/P0.4). Non-destructive; reruns no compute.
    Audit {
        /// Library precursors parquet (the full candidate search space).
        #[arg(long)]
        lib_precursors: String,
        /// psms parquet from `extract`.
        #[arg(long)]
        psms_extracted: String,
        /// competed parquet from `compete`.
        #[arg(long)]
        competed: String,
        /// scored parquet from `rescore`.
        #[arg(long)]
        psms_scored: String,
        /// Output candidate_audit.parquet.
        #[arg(long)]
        out: String,
        /// Precursor q-value threshold for passed_precursor_fdr / reported.
        #[arg(long, default_value_t = 0.01)]
        q: f64,
        /// Run identifier stamped on every row.
        #[arg(long, default_value = "run")]
        run_id: String,
        /// Optional protein substring marking entrapment candidates (e.g. _HUMAN).
        #[arg(long, default_value = "")]
        entrapment_substr: String,
    },
    /// Write peptides.tsv + precursors.tsv + proteins.tsv from a scored PSM table, or
    /// the experiment-wide three for a `run-experiment` output directory.
    ///
    /// peptides.tsv is selected on peptide_q_value (about one precursor per base
    /// peptide), precursors.tsv on precursor_q (every accepted peptidoform + charge),
    /// proteins.tsv on pg_q_value.
    Report {
        /// A single run's scored table. Either this or --experiment-dir.
        #[arg(
            long,
            conflicts_with = "experiment_dir",
            required_unless_present = "experiment_dir"
        )]
        psms_scored: Option<String>,
        /// A `run-experiment` output directory: rewrite its experiment-wide
        /// peptides.tsv, precursors.tsv and proteins.tsv (one quantity column per run) from the
        /// pooled scored table, per-run quantities and cross-run LFQ named in its
        /// experiment_manifest.json, at another --q if wanted.
        #[arg(long)]
        experiment_dir: Option<String>,
        /// Where the three TSVs go. Defaults to --experiment-dir in experiment mode.
        #[arg(long, required_unless_present = "experiment_dir")]
        out_dir: Option<String>,
        #[arg(long, conflicts_with = "experiment_dir")]
        peptide_quant: Option<String>,
        #[arg(long, conflicts_with = "experiment_dir")]
        protein_quant: Option<String>,
        /// A `localise` table of the run: adds the localisation columns to peptides.tsv and
        /// precursors.tsv and writes sites.tsv. In experiment mode the tables the manifest names are used.
        #[arg(long, conflicts_with = "experiment_dir")]
        localisation: Option<String>,
        /// A FASTA to number the sites of sites.tsv on their proteins.
        #[arg(long)]
        fasta: Option<String>,
        /// The protein annotations that fill the `protein_ids`, `protein_names` and `genes`
        /// columns of the three TSVs: a protein annotation table
        /// (`protein_annotations.parquet`), or a library precursor table that carries those
        /// columns. Default: the table the experiment manifest names, else the one beside
        /// --psms-scored or in --experiment-dir; without one the columns are empty, with a
        /// warning.
        #[arg(long)]
        protein_annotations: Option<String>,
        /// Reported q threshold. Defaults to `quant.q_threshold` from `--config`
        /// when that is given, otherwise 0.01. An explicit value always wins.
        #[arg(long)]
        q: Option<f64>,
        /// Read `quant.q_threshold` from this config, so a standalone report uses the
        /// same threshold as the `run` that produced the table.
        ///
        /// Without it, a config setting `quant.q_threshold = 0.05` yielded 0.05 from
        /// `run` and 0.01 from `report` on the same scored table, silently.
        #[arg(long)]
        config: Option<String>,
    },
    /// Show, trim or clear the engine's caches: FASTA-built libraries and DeepLC's trunk
    /// projection (docs/14, "The engine's caches").
    Cache {
        /// `show` lists the cache root, the bound (MUMDIA_CACHE_MAX_GB) and each cache's
        /// directory, entries and size; `prune` applies the bound now, as the end of a run
        /// does; `clear` removes every entry, however recently used.
        #[arg(value_enum, default_value_t = CacheAction::Show)]
        action: CacheAction,
        /// Resolve the two cache settings from this configuration (default: the engine
        /// defaults, `"auto"` for both).
        #[arg(long)]
        config: Option<String>,
        /// Emit the result as JSON on stdout. The desktop application lists and clears
        /// the caches through it.
        #[arg(long)]
        json: bool,
    },
    /// Check that the configured Python sidecar environments are usable.
    Doctor {
        #[arg(long)]
        config: Option<String>,
        /// Emit the report as JSON on stdout instead of prose on stdout.
        ///
        /// For a caller that has to act on the result rather than read it: the
        /// desktop application renders one row per role and offers to install what
        /// is missing, which means it needs the modules and versions as data, not a
        /// paragraph to regex. The exit status is unchanged.
        #[arg(long)]
        json: bool,
        /// Skip the real import of each interpreter's packages and only check that they
        /// are installed.
        ///
        /// By default every interpreter the configuration uses is asked to import its
        /// role's packages for real (`deeplc` first, then torch with one operation), with
        /// a 120 s bound per role. That costs seconds, and it is the only check that
        /// catches a package which is installed but cannot load, such as a torch whose
        /// DLLs fail to initialise on Windows. `MUMDIA_DOCTOR_IMPORT_CHECK=0` does the
        /// same as this flag, for a caller that cannot know whether its engine has it.
        #[arg(long)]
        no_import_check: bool,
        /// Also check that this results folder can be written (nothing is created).
        #[arg(long)]
        out_dir: Option<String>,
    },
}

/// One sidecar role, as `doctor` found it.
#[derive(serde::Serialize)]
struct RoleReport {
    /// The configuration uses the role when an interpreter is available, without
    /// requiring one (DeepLC under `rt_im_train.library_irt = auto`, IM2Deep under
    /// `predict_frag.im_predictor = auto`).
    wanted: bool,
    /// `rescore` | `deeplc` | `ms2pip` | `peptdeep` | `mbr` | `im2deep`
    role: String,
    /// The configuration field that names this interpreter.
    field: String,
    /// Does THIS configuration need the role at all.
    required: bool,
    /// `ok` | `fail` | `skip` | `warn`
    status: String,
    python: Option<String>,
    /// `configured`, an environment variable name, `CONDA_PREFIX`, `PATH`, ...
    provenance: String,
    /// What the workers for this role import.
    modules: Vec<String>,
    /// Of those, the ones this interpreter cannot import.
    missing: Vec<String>,
    /// Versions of the packages whose version changes results.
    versions: std::collections::BTreeMap<String, String>,
    /// The environment variable that overrides this role.
    env_var: String,
    /// Anything worth saying that is not a failure, such as a DeepLC below the floor.
    warnings: Vec<String>,
    /// Whether the modules were imported for real (`python::import_probe`), rather than
    /// only located. False under `--no-import-check` and for a role that was not probed.
    import_checked: bool,
    /// Of `modules`, the one the real import failed on (at most one: the probe stops at
    /// the first failure, which is the cause of any that follow).
    unloadable: Vec<String>,
    /// The end of the interpreter's stderr from the failed import, traceback included,
    /// or why the import did not finish.
    import_error: Option<String>,
    /// What to do about `import_error`, when the failure is one the engine recognises
    /// (`python::load_failure_hint`).
    hint: Option<String>,
}

/// The worker-script directory check, which runs before any interpreter.
#[derive(serde::Serialize)]
struct ScriptsReport {
    /// `ok` | `fail` | `skip`
    status: String,
    dir: String,
    /// Worker files the directory should contain but does not.
    missing: Vec<String>,
    /// False when the configuration needs no sidecar, in which case the directory
    /// is never opened and its absence is not a problem.
    needed: bool,
}

/// The whole report. `ok` is the same verdict the exit status carries.
#[derive(serde::Serialize)]
struct DoctorReport {
    ok: bool,
    /// Whether the interpreters' packages were imported for real (`--no-import-check`).
    import_check: bool,
    scripts: ScriptsReport,
    roles: Vec<RoleReport>,
    /// The Thermo `.raw` converter, if one can be found.
    ///
    /// Never a failure: reading mzML needs no converter, and the great majority of
    /// runs are mzML. It is reported so that someone who intends to search a vendor
    /// file learns now rather than at the start of a search.
    thermo: ConverterReport,
    /// ProteoWizard `msconvert`, which covers every vendor format except Thermo and
    /// is the Thermo fallback. Also never a failure.
    msconvert: ConverterReport,
    /// The on-disk caches (`mumdia::cache`): where they are, how large, and the bound.
    /// Never a failure: a run without a cache builds what it would have reused.
    caches: mumdia::cache::CachesReport,
    /// Where a run writes (`mumdia::storage`): the output directory (with `--out-dir`),
    /// the sidecar, temporary, cache and model directories, each checked for a write and a
    /// rename without creating anything. A location a run must write to that cannot be
    /// written fails the report; an unwritable cache root is a warning.
    storage: mumdia::storage::StorageReport,
}

/// `--retain`: the retention tier of the output directory (`output.retain`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum RetainArg {
    All,
    Viewer,
    Results,
}

impl From<RetainArg> for mumdia_core::config::Retain {
    fn from(r: RetainArg) -> Self {
        match r {
            RetainArg::All => Self::All,
            RetainArg::Viewer => Self::Viewer,
            RetainArg::Results => Self::Results,
        }
    }
}

/// A switch given on the command line.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum OnOff {
    Off,
    On,
}

/// What `mumdia cache` does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum CacheAction {
    Show,
    Prune,
    Clear,
}

/// Availability of one external converter.
#[derive(serde::Serialize)]
struct ConverterReport {
    /// `ok` when a converter was located, `none` when not.
    status: String,
    /// The configured value (`auto` or a path), so the report says what was searched.
    configured: String,
    path: Option<String>,
    /// Why nothing was found, when nothing was.
    detail: Option<String>,
}

/// Peaks-per-MS2-spectrum percentiles for one mzML.
///
/// The pre-flight the peak-cap decision needs. `docs/04_convert.md` is emphatic that
/// `--top-peaks-ms2` is acquisition-specific and that a value carried from another
/// run deletes fragment evidence: on one 50-window Orbitrap DIA run a 300-peak cap
/// discarded 78.6% of all MS2 peaks and cost 60% of the peptides. The playbook's
/// advice is to compute the percentiles before setting a cap, and this is that
/// computation, callable rather than described.
///
/// Reads peaks and counts them; for an mzML it does not centroid, so a profile-mode file
/// reports raw sample counts and says so. A diaPASEF `.d` (`raw::Vendor::BrukerTdf`) is
/// counted after the native reader's centroiding (`tdf`), uncapped, because that is what
/// `convert` writes for it; `max_spectra` then counts frames.
fn peak_census(
    mzml: &str,
    max_spectra: usize,
    tdf: &stages::convert::TdfParams,
) -> Result<serde_json::Value> {
    use mzdata::prelude::*;

    let native = mumdia::raw::detect(mzml) == mumdia::raw::Vendor::BrukerTdf;
    let mut counts: Vec<usize> = Vec::new();
    let mut profile = 0usize;
    let mut ms1 = 0usize;
    // How convert would read each MS2 spectrum's isolation window, for an mzML: a scanning
    // quadrupole's file that names targets and no offsets is refused without
    // `convert.isolation_half_width`, and the census says so before a run starts.
    let mut isolation = stages::convert::IsolationCensus::default();
    if native {
        (counts, ms1) = stages::convert::tdf_peak_counts(mzml, max_spectra, tdf)?;
    } else {
        // The same reader `convert` uses, so this sees exactly the spectra a run would.
        let reader =
            mzdata::MZReader::open_path(mzml).with_context(|| format!("opening {mzml}"))?;
        for (i, spec) in reader.enumerate() {
            if max_spectra > 0 && i >= max_spectra {
                break;
            }
            isolation.record(&spec);
            if spec.ms_level() != 2 {
                if spec.ms_level() == 1 {
                    ms1 += 1;
                }
                continue;
            }
            if spec.signal_continuity() == mzdata::spectrum::SignalContinuity::Profile {
                profile += 1;
            }
            let n = spec
                .raw_arrays()
                .and_then(|a| a.mzs().ok().map(|m| m.len()))
                .unwrap_or(0);
            counts.push(n);
        }
    }

    if counts.is_empty() {
        anyhow::bail!("{mzml} contains no MS2 spectra, so there is nothing to cap");
    }
    counts.sort_unstable();
    let pct = |p: f64| -> usize {
        let idx = ((counts.len() - 1) as f64 * p).round() as usize;
        counts[idx.min(counts.len() - 1)]
    };
    let total: u64 = counts.iter().map(|&c| c as u64).sum();

    // Computed before the macro: `json!` parses its values as literals and cannot
    // take an iterator chain in value position.
    let caps: Vec<serde_json::Value> = [50usize, 100, 200, 300, 500, 1000]
        .iter()
        .map(|&cap| {
            let kept: u64 = counts.iter().map(|&c| c.min(cap) as u64).sum();
            let truncated = counts.iter().filter(|&&c| c > cap).count();
            serde_json::json!({
                "cap": cap,
                "spectra_truncated": truncated,
                "fraction_of_spectra_truncated": truncated as f64 / counts.len() as f64,
                "fraction_of_peaks_discarded":
                    if total == 0 { 0.0 } else { 1.0 - kept as f64 / total as f64 },
            })
        })
        .collect();

    let mut out = serde_json::json!({
        "mzml": mzml,
        "ms1_spectra": ms1,
        "ms2_spectra": counts.len(),
        "profile_ms2_spectra": profile,
        "total_ms2_peaks": total,
        "peaks_per_ms2": {
            "min": counts[0],
            "p25": pct(0.25),
            "p50": pct(0.50),
            "p75": pct(0.75),
            "p95": pct(0.95),
            "max": counts[counts.len() - 1],
        },
        // What a cap would actually cost, which is the question being asked.
        "caps": caps,
    });
    if native {
        // Which reader counted, so a census of a `.d` is not read as an msconvert one.
        out["reader"] = serde_json::json!(mumdia::instrument::READER_TIMSRUST);
        // What `convert.tdf_min_points = "auto"` decides on, from frames over the whole run.
        let load = stages::convert::tdf_load(mzml, tdf)?;
        out["tdf_load"] = load.report();
        out["tdf_min_points_auto"] = stages::convert::auto_min_points(&[load], None)
            .min_points
            .into();
    } else {
        out["isolation"] = isolation.to_json();
    }
    Ok(out)
}

/// Report whether this configuration can actually run: which interpreter each
/// sidecar role resolves to, whether it can import what its workers import, which
/// versions it has, and whether the worker scripts are where the engine will look
/// for them.
///
/// What this replaces: the previous version probed three hard-coded interpreters
/// and reported `[skip]` for anything unset. It never probed `mbr.python`, never
/// checked that `sidecar_script_dir` existed (the most common misconfiguration,
/// and the one baked into the tracked example config), and reported no versions,
/// so a DeepLC old enough to change results looked identical to a current one.
fn doctor_report(
    cfg: &Config,
    config_path: Option<&str>,
    import_check: bool,
    out_dir: Option<&str>,
) -> DoctorReport {
    use mumdia::python::{self, Role, ALL_ROLES};

    // One real import per interpreter and module list: the roles that share an
    // interpreter usually import different lists (deeplc first for DeepLC, torch first
    // for the NN rescorer), but a configuration that names one list twice pays once.
    let mut probes: std::collections::BTreeMap<(String, Vec<String>), _> =
        std::collections::BTreeMap::new();

    let mut cfg = cfg.clone();
    let script_dir = python::resolve_script_dir(&cfg.predict_frag.sidecar_script_dir, config_path);
    cfg.predict_frag.sidecar_script_dir = script_dir.clone();

    let mut ok = true;

    // 1. Interpreters, one entry per role, resolving `auto` exactly as a run would.
    let mut roles = Vec::new();
    for role in ALL_ROLES {
        let configured = role.slot(&mut cfg).clone();
        let required = role.required_by(&cfg);
        let wanted = role.wanted_by(&cfg);
        let modules: Vec<String> = role.modules(&cfg).iter().map(|m| m.to_string()).collect();
        let explicit = configured
            .as_deref()
            .map(|v| !v.eq_ignore_ascii_case(python::AUTO))
            .unwrap_or(false);

        let mut r = RoleReport {
            role: format!("{role:?}").to_lowercase(),
            field: role.field().to_string(),
            required,
            wanted,
            status: "skip".into(),
            python: None,
            provenance: "not required".into(),
            modules,
            missing: Vec::new(),
            versions: std::collections::BTreeMap::new(),
            env_var: role.env_var().to_string(),
            warnings: Vec::new(),
            import_checked: false,
            unloadable: Vec::new(),
            import_error: None,
            hint: None,
        };

        // Neither needed nor named: say so and probe nothing. Discovery here used to
        // run for every role and then report the interpreter it happened to find as
        // "configured but not needed", which described neither the config nor the
        // outcome.
        if !required && !wanted && !explicit {
            roles.push(r);
            continue;
        }

        let (path, provenance) = if explicit {
            (configured.clone(), "configured")
        } else {
            match python::discover(role, &cfg) {
                Some((p, src)) => (Some(p), src),
                None => (None, "not found"),
            }
        };
        r.provenance = provenance.to_string();
        r.python = path.clone();

        match (&path, required) {
            (None, true) => {
                ok = false;
                r.status = "fail".into();
            }
            (None, false) => {
                r.status = "skip".into();
                if wanted {
                    r.provenance = "not found (optional)".into();
                }
            }
            (Some(p), _) => {
                let interp = std::path::Path::new(p);
                let module_refs: Vec<&str> = r.modules.iter().map(|s| s.as_str()).collect();
                match python::missing_modules(interp, &module_refs) {
                    Ok(missing) if missing.is_empty() => {
                        // Every package whose VERSION changes results, so `doctor`
                        // prints it rather than only asserting it imports.
                        for m in [
                            "deeplc", "im2deep", "torch", "mokapot", "ms2pip", "peptdeep", "numpy",
                        ] {
                            if module_refs.contains(&m) {
                                if let Some(v) = python::module_version(interp, m) {
                                    r.versions.insert(m.to_string(), v);
                                }
                            }
                        }
                        r.status = if required { "ok" } else { "note" }.into();
                        // DeepLC below the floor changes results rather than only
                        // performance: the default RT workflow calibrates base-model
                        // predictions, and the 4.0.0a2 multitask preview memorised its
                        // anchors badly enough to invert RT-model rankings
                        // (docs/08_rt_im_train.md). The engine refuses to launch a DeepLC
                        // worker below `MIN_DEEPLC_VERSION`, so doctor fails here too
                        // rather than warning about a run that cannot start.
                        if let Some((module, floor)) =
                            role.version_floor().filter(|_| required || wanted)
                        {
                            let want = python::fmt_version(floor);
                            let probed = r
                                .versions
                                .get(module)
                                .cloned()
                                .or_else(|| python::module_version(interp, module));
                            match python::judge_version(probed, floor) {
                                python::FloorCheck::Met(_) => {}
                                python::FloorCheck::TooOld(v) => {
                                    ok = false;
                                    r.status = "fail".into();
                                    r.warnings.push(format!(
                                        "{module} {v} is older than the required {want}; \
                                         the engine refuses to launch the {module} workers with \
                                         it (pip install '{module}>={want}')"
                                    ));
                                }
                                python::FloorCheck::Unknown => {
                                    ok = false;
                                    r.status = "fail".into();
                                    r.warnings.push(format!(
                                        "cannot determine the {module} version; {want} or \
                                         newer is required"
                                    ));
                                }
                            }
                        }
                        // Located is not loadable: `find_spec` never loads a native
                        // library, so a torch whose DLLs cannot initialise passed every
                        // check above and then ended a search minutes in. A role the run
                        // will use (required, or wanted and found) fails `doctor` on it.
                        if import_check && r.status != "fail" {
                            let key = (p.clone(), r.modules.clone());
                            let probed = probes
                                .entry(key)
                                .or_insert_with(|| {
                                    python::import_probe(
                                        interp,
                                        &module_refs,
                                        python::IMPORT_PROBE_TIMEOUT,
                                    )
                                    .map_err(|e| e.to_string())
                                })
                                .clone();
                            r.import_checked = true;
                            let blocking = required || wanted;
                            let failed = match probed {
                                Ok(python::ImportProbe::Loaded) => false,
                                Ok(python::ImportProbe::Unloadable { module, detail }) => {
                                    r.hint = python::load_failure_hint(&detail).map(str::to_string);
                                    r.unloadable.push(module);
                                    r.import_error = Some(detail);
                                    true
                                }
                                Ok(python::ImportProbe::TimedOut { seconds }) => {
                                    r.import_error = Some(format!(
                                        "importing {} did not finish within {seconds} s",
                                        r.modules.join(", ")
                                    ));
                                    true
                                }
                                Err(e) => {
                                    r.import_error = Some(e);
                                    true
                                }
                            };
                            if failed {
                                if blocking {
                                    ok = false;
                                }
                                r.status = if blocking { "fail" } else { "warn" }.into();
                            }
                        }
                    }
                    Ok(missing) => {
                        if required {
                            ok = false;
                        }
                        r.status = if required { "fail" } else { "warn" }.into();
                        r.missing = missing;
                    }
                    Err(e) => {
                        if required {
                            ok = false;
                        }
                        r.status = if required { "fail" } else { "warn" }.into();
                        r.warnings.push(e.to_string());
                    }
                }
            }
        }
        roles.push(r);
    }

    // 2. Worker scripts, for every role the run will use: a required one, and a wanted one
    //    whose interpreter resolved, which the default library search runs (the DeepLC
    //    re-prediction and multi-head calibration). Skipped when there is none: the native
    //    predictors and `native_tda` are the default, and that run must not be failed for
    //    a directory it never opens.
    let in_use: Vec<Role> = ALL_ROLES
        .into_iter()
        .zip(&roles)
        .filter(|(_, r)| r.required || (r.wanted && r.python.is_some()))
        .map(|(role, _)| role)
        .collect();
    let dir = std::path::Path::new(&script_dir);
    let scripts = if in_use.is_empty() {
        ScriptsReport {
            status: "skip".into(),
            dir: script_dir.clone(),
            missing: Vec::new(),
            needed: false,
        }
    } else if !dir.is_dir() {
        ok = false;
        ScriptsReport {
            status: "fail".into(),
            dir: script_dir.clone(),
            missing: Vec::new(),
            needed: true,
        }
    } else {
        let mut missing: Vec<String> = Vec::new();
        for role in &in_use {
            for worker in role.workers() {
                if !dir.join(worker).exists() {
                    missing.push(worker.to_string());
                }
            }
        }
        missing.sort_unstable();
        missing.dedup();
        if !missing.is_empty() {
            ok = false;
        }
        ScriptsReport {
            status: if missing.is_empty() { "ok" } else { "fail" }.into(),
            dir: script_dir.clone(),
            missing,
            needed: true,
        }
    };

    // The converters are probed but never gate `ok`: an mzML run does not need them,
    // and failing `doctor` for programs most configurations never call would train
    // people to ignore this command.
    let report_of = |r: anyhow::Result<std::path::PathBuf>, configured: &str| match r {
        Ok(p) => ConverterReport {
            status: "ok".into(),
            configured: configured.to_string(),
            path: Some(p.display().to_string()),
            detail: None,
        },
        Err(e) => ConverterReport {
            status: "none".into(),
            configured: configured.to_string(),
            path: None,
            detail: Some(e.to_string()),
        },
    };
    let thermo = report_of(
        mumdia::raw::locate_parser(&cfg.convert.thermo_raw_parser),
        &cfg.convert.thermo_raw_parser,
    );
    let msconvert = report_of(
        mumdia::raw::locate_msconvert(&cfg.convert.msconvert),
        &cfg.convert.msconvert,
    );

    let storage = mumdia::storage::report(out_dir);
    DoctorReport {
        ok: ok && storage.ok,
        import_check,
        scripts,
        roles,
        thermo,
        msconvert,
        caches: mumdia::cache::report(&cfg),
        storage,
    }
}

/// Render the report as the prose a person reads in a terminal.
fn print_doctor(rep: &DoctorReport) {
    println!("worker scripts");
    match rep.scripts.status.as_str() {
        "skip" => println!("  [skip] no Python sidecar is needed by this configuration"),
        "ok" => println!("  [ ok ] {}", rep.scripts.dir),
        _ if !rep.scripts.missing.is_empty() => println!(
            "  [FAIL] {}: missing {}",
            rep.scripts.dir,
            rep.scripts.missing.join(", ")
        ),
        _ => println!(
            "  [FAIL] predict_frag.sidecar_script_dir: {} is not a directory.\n\
             \x20        Point it at the `scripts/` directory that ships beside the binary.",
            rep.scripts.dir
        ),
    }

    println!("vendor format converters");
    match rep.thermo.status.as_str() {
        "ok" => println!(
            "  [ ok ] Thermo .raw: {} (convert.thermo_raw_parser = {})",
            rep.thermo.path.as_deref().unwrap_or("?"),
            rep.thermo.configured
        ),
        _ => println!("  [note] Thermo .raw: no ThermoRawFileParser (Apache-2.0) found."),
    }
    match rep.msconvert.status.as_str() {
        "ok" => println!(
            "  [ ok ] Bruker/SCIEX/Agilent/Waters: {} (convert.msconvert = {})",
            rep.msconvert.path.as_deref().unwrap_or("?"),
            rep.msconvert.configured
        ),
        _ => println!("  [note] Bruker/SCIEX/Agilent/Waters: no msconvert found."),
    }
    if rep.thermo.status != "ok" || rep.msconvert.status != "ok" {
        println!("         A converter is needed only for that vendor's files, never for");
        println!("         mzML. See docs/04_convert.md, \"Vendor formats\".");
    }

    println!("sidecar interpreters");
    for r in &rep.roles {
        let label = &r.field;
        // What a wanted role does: IM2Deep the library's 1/K0, DeepLC its retention times.
        let im2deep = r.role == "im2deep";
        match (r.status.as_str(), &r.python) {
            ("skip", _) if r.wanted && im2deep => println!(
                "  [note] {label}: no interpreter found; a diaPASEF run builds its library \
                 without predicted 1/K0.\n\x20        Set {}, or name one, to enable it.",
                r.env_var
            ),
            ("skip", _) if r.wanted => println!(
                "  [note] {label}: no interpreter found; a library-input run keeps the imported \
                 iRT and the multi-head RT calibration does not run (measured +4.8% peptides on \
                 AIF, +14.3% on Astral).\n\x20        Set {}, or name one, to enable it.",
                r.env_var
            ),
            ("skip", _) => println!("  [skip] {label}: not needed by this config"),
            ("fail", None) => println!(
                "  [FAIL] {label}: required by this config, and no usable interpreter was \
                 found.\n\x20        Set it, set {}, or activate an environment that can \
                 import {}.",
                r.env_var,
                r.modules.join(", ")
            ),
            (status, Some(p)) if r.import_error.is_some() => {
                let tag = if status == "fail" { "FAIL" } else { "warn" };
                match r.unloadable.first() {
                    Some(m) => println!(
                        "  [{tag}] {label}: {p} ({}) has {m} installed, but importing it fails:",
                        r.provenance
                    ),
                    None => println!("  [{tag}] {label}: {p} ({})", r.provenance),
                }
                for line in r.import_error.as_deref().unwrap_or("").lines() {
                    println!("\x20        | {line}");
                }
                if let Some(h) = &r.hint {
                    println!("\x20        {h}");
                }
            }
            (status, Some(p)) if r.missing.is_empty() && r.warnings.is_empty() => {
                let tag = if status == "ok" { " ok " } else { "note" };
                let notes: Vec<String> =
                    r.versions.iter().map(|(k, v)| format!("{k} {v}")).collect();
                println!(
                    "  [{tag}] {label}: {p} ({}){}",
                    r.provenance,
                    if notes.is_empty() {
                        String::new()
                    } else {
                        format!("\n\x20        {}", notes.join(", "))
                    }
                );
                if r.wanted && im2deep {
                    println!(
                        "\x20        (used by a diaPASEF run to predict the library's 1/K0; \
                         predict_frag.im_predictor = auto)"
                    );
                } else if r.wanted {
                    println!(
                        "\x20        (used by a library-input run to re-predict the library iRT; \
                         rt_im_train.library_irt = auto)"
                    );
                } else if !r.required {
                    println!("\x20        (configured but not needed by this config)");
                }
            }
            (status, Some(p)) if !r.missing.is_empty() => println!(
                "  [{}] {label}: {p} ({}) cannot import {}",
                if status == "fail" { "FAIL" } else { "warn" },
                r.provenance,
                r.missing.join(", ")
            ),
            (status, _) => {
                for w in &r.warnings {
                    println!(
                        "  [{}] {label}: {w}",
                        if status == "fail" { "FAIL" } else { "warn" }
                    );
                }
            }
        }
    }

    print_caches(&rep.caches);
    print_storage(&rep.storage);

    if rep.ok {
        println!("mumdia doctor: configuration is runnable");
    }
}

/// Bytes as GiB, two decimals.
fn gib(b: u64) -> String {
    format!("{:.2} GiB", b as f64 / (1024.0 * 1024.0 * 1024.0))
}

/// The cache section of `doctor`, and the whole of `mumdia cache`.
fn print_caches(caches: &mumdia::cache::CachesReport) {
    println!("caches");
    match &caches.root {
        Some(root) => println!(
            "  [ ok ] root: {root} (from {}; MUMDIA_CACHE_DIR moves it)",
            caches.root_source
        ),
        None => println!(
            "  [note] root: none ({}), so the \"auto\" caches are off",
            caches.root_source
        ),
    }
    println!(
        "  [ ok ] limit: {} for the caches together (MUMDIA_CACHE_MAX_GB)",
        caches.max_bytes.map_or("unlimited".to_string(), gib)
    );
    for c in &caches.caches {
        match &c.dir {
            Some(dir) => println!(
                "  [ ok ] {}: {dir}{}, {} entries, {}",
                c.field,
                if c.auto { " (auto)" } else { "" },
                c.entries,
                gib(c.bytes)
            ),
            None => match c.setting.as_deref() {
                Some(v) if v.trim().eq_ignore_ascii_case(mumdia::cache::AUTO) => println!(
                    "  [skip] {}: off (\"auto\", and there is no cache root)",
                    c.field
                ),
                v => println!(
                    "  [skip] {}: off (setting {})",
                    c.field,
                    v.unwrap_or("null")
                ),
            },
        }
    }
}

/// The storage section of `doctor`: one line per location, then its notes.
fn print_storage(storage: &mumdia::storage::StorageReport) {
    println!("storage");
    for l in &storage.locations {
        let tag = match l.status.as_str() {
            "ok" => " ok ",
            "fail" => "FAIL",
            "warn" => "warn",
            _ => "skip",
        };
        match &l.dir {
            Some(d) => {
                let free = d
                    .free_bytes
                    .map_or(String::new(), |b| format!(", {} free", gib(b)));
                println!("  [{tag}] {}: {} (from {}){free}", l.role, d.path, l.source);
                if let Some(e) = &d.error {
                    println!("         not writable: {e}");
                }
                for n in &d.notes {
                    println!("         {n}");
                }
            }
            None => println!("  [{tag}] {}: {}", l.role, l.source),
        }
        if let Some(detail) = &l.detail {
            println!("         {detail}");
        }
    }
}

/// Refuse a search for what can be known before its vendor inputs are converted.
///
/// The orchestrators check all of this again first thing, but they are entered after
/// `raw::ensure_mzml_all`, and a conversion takes minutes per file: an experiment of 80
/// vendor files converted for hours and then stopped on a library path with a typo or an
/// interpreter that is not installed. Checked here: an input given twice, an input,
/// library or FASTA that does not exist, a library given by halves, and the interpreters
/// the configuration requires (resolved on a copy, exactly as the orchestrator resolves
/// them on its own).
fn refuse_before_conversion(
    cfg: &Config,
    inputs: &[String],
    fasta: Option<&str>,
    lib_precursors: Option<&str>,
    lib_fragments: Option<&str>,
) -> Result<()> {
    refuse_duplicate_inputs(inputs)?;
    let exists = |p: &str| std::path::Path::new(p).exists();
    if let Some(m) = inputs.iter().find(|m| !exists(m)) {
        anyhow::bail!("--mzml not found: {m}");
    }
    match (lib_precursors, lib_fragments) {
        (Some(lp), Some(lf)) => {
            for (flag, path) in [("--lib-precursors", lp), ("--lib-fragments", lf)] {
                if !exists(path) {
                    anyhow::bail!("{flag} not found: {path}");
                }
            }
        }
        (None, None) => match fasta {
            Some(f) if exists(f) => {}
            Some(f) => anyhow::bail!("--fasta not found: {f}"),
            None => anyhow::bail!(
                "provide either --fasta (to digest a library) or both --lib-precursors and \
                 --lib-fragments (library-input mode)"
            ),
        },
        _ => anyhow::bail!("library-input mode requires both --lib-precursors and --lib-fragments"),
    }
    python::resolve(&mut cfg.clone())?;
    Ok(())
}

/// Refuse one acquisition given twice, compared as files (`./a.raw` and `a.raw`, a link,
/// another case of the name on Windows). The two runs would be one run pooled twice, and
/// with `convert.keep_converted_mzml = false` the first deletes the converted mzML the
/// second is about to open.
fn refuse_duplicate_inputs(inputs: &[String]) -> Result<()> {
    let mut seen: std::collections::BTreeMap<std::path::PathBuf, &str> =
        std::collections::BTreeMap::new();
    for input in inputs {
        let key = std::fs::canonicalize(input).unwrap_or_else(|_| std::path::PathBuf::from(input));
        if let Some(first) = seen.insert(key, input) {
            anyhow::bail!(
                "--mzml names one file twice: {first} and {input}. Each input is searched as \
                 a run of its own; give each acquisition once"
            );
        }
    }
    Ok(())
}

/// A path the experiment manifest recorded, found again after the experiment directory was
/// moved, renamed, or is addressed from another working directory.
///
/// The manifest records paths as the run wrote them (`out/r0/peptide_quant.parquet`), and
/// `report --experiment-dir` used them verbatim, so it read nothing once `out` was no
/// longer where, or what, it had been. When the recorded path does not exist, the longest
/// tail of it that exists under `exp` is taken instead; when none does, the recorded path
/// is returned for the reader's own error to name.
fn in_experiment_dir(exp: &str, recorded: &str) -> String {
    let path = std::path::Path::new(recorded);
    if path.exists() {
        return recorded.to_string();
    }
    let parts: Vec<std::path::Component> = path
        .components()
        .filter(|c| matches!(c, std::path::Component::Normal(_)))
        .collect();
    (0..parts.len())
        .map(|skip| {
            parts[skip..]
                .iter()
                .fold(std::path::PathBuf::from(exp), |p, c| p.join(c))
        })
        .find(|candidate| candidate.exists())
        .map_or_else(
            || recorded.to_string(),
            |found| found.to_string_lossy().into_owned(),
        )
}

/// `<exp>/experiment_manifest.json`, parsed, with its path for messages. Refused without
/// an `experiment` block, which every reader of it needs.
fn read_experiment_manifest(exp: &str) -> Result<(String, serde_json::Value)> {
    let path = format!("{exp}/experiment_manifest.json");
    let text = std::fs::read_to_string(&path).with_context(|| format!("reading {path}"))?;
    let m: serde_json::Value =
        serde_json::from_str(&text).with_context(|| format!("parsing {path}"))?;
    if m.get("experiment").is_none() {
        anyhow::bail!("{path} has no `experiment` block");
    }
    Ok((path, m))
}

/// The string list `experiment.<key>` of a manifest from [`read_experiment_manifest`].
fn manifest_strs(path: &str, m: &serde_json::Value, key: &str) -> Result<Vec<String>> {
    m["experiment"]
        .get(key)
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect()
        })
        .ok_or_else(|| anyhow::anyhow!("{path}: experiment.{key} missing"))
}

/// The complete bands of a grouped run, for `mumdia pool`, or an error that names every
/// band that is not complete.
///
/// The command exists for a run that was killed after its search, and a killed run is
/// exactly where a band can be missing or half written. Dropping the bands without a
/// competed table pooled the rest and exited 0: a run-level table short of whole m/z
/// ranges, with nothing to say so. The bands expected are those of `plan.json` when the
/// run wrote one, and otherwise `g00` up to the highest band directory found.
fn complete_bands(groups_dir: &str, psms: bool) -> Result<Vec<stages::pool::BandArtifacts>> {
    let dirs: std::collections::BTreeMap<u32, std::path::PathBuf> =
        numbered_band_dirs(groups_dir)?.into_iter().collect();
    let plan_path = std::path::Path::new(groups_dir).join("plan.json");
    let planned: Option<Vec<u32>> = plan_path
        .exists()
        .then(|| -> Result<Vec<u32>> {
            let plan: serde_json::Value = mumdia_io::json::read_json(&plan_path.to_string_lossy())?;
            plan["bands"]
                .as_array()
                .map(|bands| {
                    bands
                        .iter()
                        .filter_map(|b| b["index"].as_u64().map(|i| i as u32))
                        .collect()
                })
                .ok_or_else(|| anyhow::anyhow!("{} names no bands", plan_path.display()))
        })
        .transpose()?;
    let expected: Vec<u32> = match planned {
        Some(indices) => indices,
        None => (0..dirs.keys().next_back().map_or(0, |&last| last + 1)).collect(),
    };
    if expected.is_empty() {
        anyhow::bail!("no band directory (g00, g01, ...) under {groups_dir}");
    }
    let mut bands = Vec::with_capacity(expected.len());
    let mut incomplete: Vec<String> = Vec::new();
    for i in expected {
        let Some(dir) = dirs.get(&i) else {
            incomplete.push(format!("g{i:02} (no directory)"));
            continue;
        };
        let f = |n: &str| dir.join(n).to_string_lossy().to_string();
        let band = stages::pool::BandArtifacts {
            psms: f("psms_extracted.parquet"),
            chromatograms: f("chromatograms.parquet"),
            competed: f("psms_competed.parquet"),
        };
        let mut needed = vec![&band.competed, &band.chromatograms];
        if psms {
            needed.push(&band.psms);
        }
        let missing: Vec<&str> = needed
            .into_iter()
            .filter(|p| !std::path::Path::new(p).exists())
            .filter_map(|p| std::path::Path::new(p).file_name()?.to_str())
            .collect();
        if missing.is_empty() {
            bands.push(band);
        } else {
            incomplete.push(format!(
                "{} (no {})",
                dir.file_name().unwrap_or_default().to_string_lossy(),
                missing.join(", ")
            ));
        }
    }
    if !incomplete.is_empty() {
        anyhow::bail!(
            "{groups_dir} is not a finished search: {} of its {} bands are incomplete: {}. \
             Pooling the others would write run-level tables that lack whole m/z ranges; \
             finish the search of those bands (rerun into a fresh output directory)",
            incomplete.len(),
            incomplete.len() + bands.len(),
            incomplete.join("; ")
        );
    }
    Ok(bands)
}

/// The band directories of a grouped run (`g00`, `g01`, ...) with their band numbers, in
/// band order, which is the pooled row order: by number, so `g100` follows `g99`, not `g10`.
fn numbered_band_dirs(groups_dir: &str) -> Result<Vec<(u32, std::path::PathBuf)>> {
    let mut dirs: Vec<(u32, std::path::PathBuf)> = std::fs::read_dir(groups_dir)
        .with_context(|| format!("reading {groups_dir}"))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .filter_map(|p| {
            let digits = p.file_name()?.to_str()?.strip_prefix('g')?;
            if !digits.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            Some((digits.parse().ok()?, p))
        })
        .collect();
    dirs.sort();
    Ok(dirs)
}

/// Parse a config file without touching the sidecar interpreter fields.
///
/// `doctor` wants this: its whole job is to report what a configuration would resolve to
/// and why, including when resolution would fail, so it must see the file as written. So
/// do `report` and `sub-library`, which start no sidecar and hash no configuration, and
/// would otherwise probe every interpreter the configuration names.
fn load_config_raw(path: &Option<String>) -> Result<Config> {
    match path {
        Some(p) => {
            let s = std::fs::read_to_string(p).with_context(|| {
                format!("failed to read config file {p} (check the path and spelling)")
            })?;
            Config::from_json(&s).with_context(|| format!("invalid config in {p}"))
        }
        None => Ok(Config::default()),
    }
}

/// Parse a config file and resolve everything path-shaped in it: the sidecar
/// interpreters (including the `"auto"` sentinel) and the worker script directory.
///
/// Every subcommand except `doctor` goes through here, which is the point. Resolution
/// used to happen only inside the two orchestrators, so `mumdia rescore`,
/// `mumdia predict-frag` and `mumdia mbr` took the word "auto" literally and tried to
/// execute a program by that name — while all three shipped example configs, and the
/// documented standalone-stage workflow, use `"auto"`. Resolving here means one
/// behaviour for every entry point.
///
/// Cost on the native path is nil: `python::resolve` probes only the roles that
/// `Role::required_by` says this configuration actually uses, and the default
/// configuration uses none.
fn load_config(path: &Option<String>) -> Result<Config> {
    let mut cfg = load_search_config(path)?;
    // The automatic keys of the ZT Scan analysis are off for a standalone stage: only `run`
    // and `run-experiment` detect a ZT Scan run and calibrate its Q1 sweep (docs/37_ztscan.md,
    // "Automatic for ZT Scan files"). A key set explicitly is kept, and what it reads checked.
    cfg.resolve_ztscan_standalone()
        .map_err(|e| anyhow::anyhow!("invalid config: {e}"))?;
    Ok(cfg)
}

/// [`load_config`] for `run` and `run-experiment`, which resolve the automatic keys of the
/// ZT Scan analysis themselves, from their inputs (`mumdia::ztscan`).
fn load_search_config(path: &Option<String>) -> Result<Config> {
    let mut cfg = load_config_raw(path)?;
    cfg.predict_frag.sidecar_script_dir =
        python::resolve_script_dir(&cfg.predict_frag.sidecar_script_dir, path.as_deref());
    // BEST EFFORT, not Require. `Role::required_by` answers "does this configuration use
    // the role", which is not the same question as "does the subcommand I am about to run
    // use it": a `mumdia search-seed` with `rescore.classifier = entrapment` would
    // otherwise fail at config load demanding a mokapot interpreter for a rescorer that
    // stage never invokes. The two orchestrators call `python::resolve` themselves, and
    // keep the strict behaviour, which is where early failure actually pays.
    python::resolve_with(&mut cfg, python::Strictness::BestEffort)?;
    Ok(cfg)
}

/// `mumdia localise --experiment-dir`: the `localise` stage on the runs of a finished
/// run-experiment, from the inputs its manifest and run directories name, as
/// `run-experiment` runs it (one temperature for the runs, then the combination).
fn localise_experiment_dir(
    exp: &str,
    out_dir: Option<&str>,
    sources: &[u32],
    fasta: Option<&str>,
    cfg: &Config,
    ch: &str,
) -> Result<()> {
    let (manifest_path, mut m) = read_experiment_manifest(exp)?;
    let names = manifest_strs(&manifest_path, &m, "runs")?;
    let second_pass = m["experiment"]
        .get("second_pass")
        .is_some_and(|v| !v.is_null());
    let chosen: Vec<usize> = if sources.is_empty() {
        (0..names.len()).collect()
    } else {
        for &s in sources {
            if s as usize >= names.len() {
                anyhow::bail!("--sources {s}: the experiment has {} runs", names.len());
            }
        }
        let mut v: Vec<usize> = sources.iter().map(|&s| s as usize).collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    let in_place = out_dir.is_none();
    let out_root = out_dir.unwrap_or(exp).to_string();
    let run_dir = |i: usize| format!("{exp}/{}", names[i]);
    let scored: Vec<String> = chosen
        .iter()
        .map(|&i| format!("{}/scored.parquet", run_dir(i)))
        .collect();
    let spectra: Vec<String> = chosen
        .iter()
        .map(|&i| format!("{}/spectra/spectra_ms2.parquet", run_dir(i)))
        .collect();
    let mass_cals: Vec<String> = chosen
        .iter()
        .map(|&i| mumdia::masscal::json_path(&format!("{}/seed_psms.parquet", run_dir(i))))
        .collect();
    let extracted: Vec<String> = chosen
        .iter()
        .map(|&i| {
            if second_pass {
                format!("{exp}/second_pass/{}/psms_extracted.parquet", names[i])
            } else {
                format!("{}/psms_extracted.parquet", run_dir(i))
            }
        })
        .collect();
    let tables: Vec<String> = chosen
        .iter()
        .map(|&i| format!("{out_root}/{}/localisation.parquet", names[i]))
        .collect();
    for t in &tables {
        if let Some(parent) = std::path::Path::new(t).parent() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let combined = (cfg.localise.combine_runs && chosen.len() > 1)
        .then(|| format!("{out_root}/localisation_experiment.parquet"));
    let s = stages::localise::run_experiment(stages::localise::ExperimentLocaliseParams {
        runs: chosen
            .iter()
            .enumerate()
            .map(|(k, &i)| stages::localise::LocaliseParams {
                scored: &scored[k],
                spectra_ms2: &spectra[k],
                mass_cal: Some(&mass_cals[k]),
                psms_extracted: Some(&extracted[k]),
                source: Some(i as u32),
                out: &tables[k],
                cfg: &cfg.localise,
                variable_mods: &cfg.peptidoforms.variable_mods,
                fasta,
                n_term_met_excision: cfg.digest.n_term_met_excision,
                fallback_tol_ppm: cfg.extract.frag_tol_ppm,
                config_hash: ch,
            })
            .collect(),
        out: combined.as_deref(),
        config_hash: ch,
    })?;
    // Recorded for `mumdia report --experiment-dir`, which reads the tables from the manifest.
    if in_place && chosen.len() == names.len() {
        if let Some(block) = m.get_mut("experiment").and_then(|v| v.as_object_mut()) {
            block.insert("localisation".into(), serde_json::json!(tables));
            block.insert(
                "sites".into(),
                serde_json::json!(format!("{exp}/sites.tsv")),
            );
            match &combined {
                Some(x) => block.insert("localisation_experiment".into(), serde_json::json!(x)),
                None => block.remove("localisation_experiment"),
            };
        }
        mumdia_io::json::write_json(&manifest_path, &m)?;
    }
    for (k, r) in s.runs.iter().enumerate() {
        println!(
            "MuMDIA localise: {}: {} of {} target peaks with a choice localised  {}",
            names[chosen[k]], r.localised_target_peaks, r.ambiguous_target_peaks, tables[k]
        );
    }
    println!("  run temperature {:.3}", s.temperature);
    if let (Some(c), Some(x)) = (&s.combined, &combined) {
        println!(
            "MuMDIA localise: experiment: {} consensus peaks, {} of {} with a choice localised \
             at temperature {:.3}\n  {x}",
            c.consensus_peaks, c.localised, c.with_a_choice, c.temperature
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    // The reference point for the orchestrators' pre-stage timer, before anything else.
    mumdia::prestage::mark_process_start();
    // mzdata panics on every scan of a `.raw` whose metadata names no model (the scan's
    // analyzer maps to no instrument configuration) unless this is set. Set here, before
    // any other thread exists; the instrument is recorded from the scan filters instead
    // (`convert::open_thermo`). A value the user set is kept.
    #[cfg(feature = "thermo")]
    if std::env::var_os("MZDATA_IGNORE_UNKNOWN_INSTRUMENT").is_none() {
        std::env::set_var("MZDATA_IGNORE_UNKNOWN_INSTRUMENT", "silent");
    }
    // The dispatch in `real_main` is one large function whose arms keep their locals in
    // a single frame, and without optimisation that frame exceeds the 1 MiB main-thread
    // stack Windows reserves: the debug binary overflowed on `--version` before printing
    // anything (docs/30 R9). The CLI therefore runs on a thread with a generous
    // reservation; pages are committed only as they are touched, so release builds pay
    // nothing for it. `tests/cli_version.rs` runs the built binary to keep this true.
    const MAIN_STACK_BYTES: usize = 256 << 20;
    let handle = std::thread::Builder::new()
        .name("mumdia-main".into())
        .stack_size(MAIN_STACK_BYTES)
        .spawn(real_main)
        .context("spawning the main thread")?;
    match handle.join() {
        Ok(result) => result,
        // The panic hook has already printed the message and location.
        Err(_) => anyhow::bail!("mumdia stopped on an internal error (see the panic above)"),
    }
}

fn real_main() -> Result<()> {
    // Held for the whole process: dropping the guard is what writes dhat-heap.json into
    // the working directory, so it must outlive the stage that is being profiled.
    #[cfg(feature = "dhat-heap")]
    let _dhat = dhat::Profiler::new_heap();
    let cli = Cli::parse();
    mumdia_io::init_logging_level(cli.log_filter().as_deref());
    // Before any thread pool exists, because it sets environment variables. `doctor`
    // reports an unusable temporary directory instead of stopping on it.
    let storage = mumdia::storage::apply(&mumdia::storage::StorageFlags {
        cache_dir: cli.cache_dir.clone(),
        temp_dir: cli.temp_dir.clone(),
    });
    if let Err(e) = storage {
        if !matches!(cli.cmd, Cmd::Doctor { .. }) {
            return Err(e);
        }
        tracing::warn!("{e:#}");
    }
    apply_threads(cli.threads)?;
    match cli.cmd {
        Cmd::Convert {
            mzml,
            out_dir,
            config,
            max_spectra,
            top_peaks_ms2,
            top_peaks_ms1,
        } => {
            let mut cfg = load_config(&config)?;
            // A vendor file is converted to mzML first; an mzML passes through untouched.
            // The output directory is the fallback location for the converted file when
            // the input sits somewhere unwritable.
            let input = mzml.clone();
            let mzml = mumdia::raw::ensure_mzml(
                &mzml,
                &cfg.convert,
                Some(std::path::Path::new(&out_dir)),
            )?;
            // `convert.isolation_half_width` unset is automatic: a SCIEX ZT Scan DIA file is
            // read with the half-width its isolation census suggests, as `run` reads it
            // (`mumdia::ztscan`); any other file that names targets without offsets is still
            // refused.
            if cfg.convert.isolation_half_width.is_none() {
                if let mumdia::ztscan::InputKind::ZtScan(l) = mumdia::ztscan::probe(&mzml).kind {
                    tracing::info!(
                        "convert: SCIEX ZT Scan DIA input ({} quadrupole positions, {:.4} m/z \
                         apart): read with the Q1 half-width {} m/z its isolation census \
                         suggests (convert.isolation_half_width)",
                        l.positions,
                        l.step,
                        l.half_width
                    );
                    cfg.convert.isolation_half_width = Some(l.half_width);
                }
            }
            // The caps are also recorded in the convert report.
            let config_hash = stages::convert::provenance_hash(
                &cfg.canonical_json(),
                max_spectra,
                top_peaks_ms2,
                top_peaks_ms1,
            );
            stages::convert::run(stages::convert::ConvertParams {
                mzml: &mzml,
                out_dir: &out_dir,
                max_spectra,
                top_peaks_ms2,
                top_peaks_ms1,
                config_hash: &config_hash,
                tdf: stages::convert::TdfParams::from_config(&cfg.convert),
                isolation_half_width: cfg.convert.isolation_half_width,
            })?;
            // `convert.keep_converted_mzml = false`, as `run` honours it: the mzML made from
            // a vendor input is read by nothing once the spectra are written. An mzML given
            // as the input is never one of these.
            if !cfg.convert.keep_converted_mzml {
                for made in mumdia::raw::converted_paths(
                    std::slice::from_ref(&input),
                    std::slice::from_ref(&mzml),
                ) {
                    match std::fs::remove_file(&made) {
                        Ok(()) => tracing::info!(
                            mzml = %made,
                            "convert: deleted the converted mzML now that its spectra are \
                             written (convert.keep_converted_mzml = false)"
                        ),
                        Err(e) => tracing::warn!(
                            mzml = %made,
                            error = %e,
                            "convert: could not delete the converted mzML"
                        ),
                    }
                }
            }
        }
        Cmd::Digest { fasta, out, config } => {
            let cfg = load_config(&config)?;
            stages::digest::run(stages::digest::DigestParams {
                fasta: &fasta,
                out: &out,
                cfg: &cfg.digest,
                rng_seed: cfg.rng_seed,
                protein_n_term: cfg.peptidoforms.has_protein_n_term_rule(),
            })?;
        }
        Cmd::Peptidoforms {
            peptides,
            out,
            config,
        } => {
            let cfg = load_config(&config)?;
            stages::peptidoforms::run(stages::peptidoforms::PeptidoformsParams {
                peptides: &peptides,
                out: &out,
                cfg: &cfg.peptidoforms,
            })?;
        }
        Cmd::PredictFrag {
            peptidoforms,
            out_precursors,
            out_fragments,
            work_dir,
            config,
        } => {
            let cfg = load_config(&config)?;
            stages::rt_health::refuse_native_predictors(&cfg, true, "predict-frag")?;
            stages::predict_frag::run(stages::predict_frag::PredictFragParams {
                // The standalone stage cannot know that a multi-head calibration follows.
                rt_placeholder: false,
                peptidoforms: &peptidoforms,
                out_precursors: &out_precursors,
                out_fragments: &out_fragments,
                work_dir: &work_dir,
                cfg: &cfg.predict_frag,
                // No run: `im_predictor = auto` predicts nothing here (an explicit
                // `im2deep` still does).
                run_has_im: false,
            })?;
        }
        Cmd::SearchSeed {
            ms2,
            lib_precursors,
            lib_fragments,
            out,
            config,
        } => {
            let mut cfg = load_config(&config)?;
            // `rt_prior = auto` is off here (no input to decide on). An explicit prior gets the
            // DeepLC interpreter it predicts the seed rows with on a placeholder library iRT.
            if !cfg.search_seed.rt_prior.is_off() {
                cfg.predict_frag.sidecar_script_dir = mumdia::python::resolve_script_dir(
                    &cfg.predict_frag.sidecar_script_dir,
                    config.as_deref(),
                );
                mumdia::python::resolve_with(&mut cfg, mumdia::python::Strictness::BestEffort)?;
                cfg.resolve_seed_rt_prior(false);
            }
            stages::search_seed::run(stages::search_seed::SearchSeedParams {
                observed_im_q: cfg.rt_im_train.seed_observed_im_q(),
                anchor_ladder: cfg.rt_im_train.seed_anchor_ladder(),
                precursor_span: None,
                fragment_offset: None,
                // Standalone: this invocation decodes the run itself.
                ms2_scans: None,
                emit_calibrants: false,
                library: None,
                ms2: &ms2,
                library_precursors: &lib_precursors,
                library_fragments: &lib_fragments,
                out: &out,
                cfg: &cfg.search_seed,
                bucket_size: cfg.extract.bucket_size,
            })?;
        }
        Cmd::RtImTrain {
            seed_psms,
            lib_precursors,
            out_windows,
            out_cal,
            config,
        } => {
            let cfg = load_config(&config)?;
            // `finetune_deeplc` is honored only by the `run` / `run-experiment`
            // orchestrators, which invoke the sidecar BEFORE this stage. The
            // standalone stage never fine-tunes, and silently ignoring the flag
            // made 83 production runs read as fine-tuned when they were not.
            if cfg.rt_im_train.finetune_deeplc {
                tracing::warn!(
                    "rt_im_train.finetune_deeplc is set but `mumdia rt-im-train` never \
                     fine-tunes; only `run`/`run-experiment` invoke the DeepLC sidecar. \
                     Pass a pre-fine-tuned --library-precursors table, or use `run`."
                );
            }
            if cfg.rt_im_train.window_holdout_frac > 0.0 && !cfg.rt_im_train.finetune_deeplc {
                tracing::warn!(
                    "rt_im_train.window_holdout_frac is set without finetune_deeplc: the \
                     holdout is honest against this stage's calibration fit, but if the \
                     library iRT came from a fine-tune that saw these anchors, the sizing \
                     is still optimistic"
                );
            }
            if cfg.rt_im_train.q1_calibrate.on() {
                tracing::warn!(
                    "rt_im_train.q1_calibrate is set but `mumdia rt-im-train` reads no spectra; \
                     only `run`/`run-experiment` calibrate the Q1 sweep"
                );
            }
            let ch = mumdia_io::hash::blake3_str(&cfg.canonical_json());
            // The anchor cut `run` uses: `q_train`, relaxed through `anchor_q_ladder` on a
            // seed short of anchors.
            let plan = stages::rt_im_train::plan_anchors(&seed_psms, &cfg.rt_im_train)?;
            let rt_cfg = stages::rt_im_train::with_anchor_cut(&cfg.rt_im_train, &plan);
            stages::rt_im_train::run(stages::rt_im_train::RtImTrainParams {
                precursor_span: None,
                anchor_irt_from_seed: false,
                seed_psms: &seed_psms,
                library_precursors: &lib_precursors,
                out_windows: &out_windows,
                out_cal: &out_cal,
                cfg: &rt_cfg,
                config_hash: &ch,
                im_window_floor: None,
                im_anchor_q: stages::rt_im_train::im_anchor_q(
                    &cfg.rt_im_train,
                    &plan,
                    cfg.search_seed.fdr_seed,
                ),
                im_psms: None,
            })?;
        }
        Cmd::SubLibrary {
            lib_precursors,
            lib_fragments,
            survivors,
            out_precursors,
            out_fragments,
            no_pair_link,
            config,
        } => {
            let _ = load_config_raw(&config)?;
            let st = stages::sub_library::run(stages::sub_library::SubLibraryParams {
                precursors: &lib_precursors,
                fragments: &lib_fragments,
                survivors: &survivors,
                out_precursors: &out_precursors,
                out_fragments: &out_fragments,
                pair_linked: !no_pair_link,
                overrides: None,
            })?;
            println!(
                "sub-library: {} precursors ({} targets, {} decoys) and {} fragment rows from \
                 {} survivors of {}",
                st.precursors,
                st.targets,
                st.decoys,
                st.fragments,
                st.survivors,
                st.library_precursors
            );
        }
        Cmd::Extract {
            ms2,
            lib_precursors,
            lib_fragments,
            run_windows,
            ms1,
            mass_cal,
            out_psms,
            out_chromatograms,
            restrict_candidates,
            fragment_offset,
            q1_cal,
            config,
        } => {
            let cfg = load_config(&config)?;
            let ch = mumdia_io::hash::blake3_str(&cfg.canonical_json());
            // The MS1 offset `run` learns from the seed PSMs (`extract.ms1_calibrate`): the seed
            // table is the one `--mass-cal` is named after (`<seed>.masscal.json`).
            let seed = mass_cal
                .as_deref()
                .and_then(|m| m.strip_suffix(".masscal.json"))
                .filter(|s| std::path::Path::new(s).is_file());
            let mut ext_cfg = match (cfg.extract.ms1_calibrate.is_on(), ms1.as_deref(), seed) {
                (true, Some(ms1), Some(seed)) => {
                    stages::ms1cal::extract_cfg(&cfg.extract, seed, ms1, cfg.rt_im_train.q_train)?
                }
                (true, Some(_), None) => {
                    tracing::warn!(
                        "extract: extract.ms1_calibrate is on, but the seed PSMs it learns the \
                         MS1 offset from are found only as the table --mass-cal is named after \
                         (<seed>.masscal.json); MS1 is read uncalibrated"
                    );
                    cfg.extract.clone()
                }
                _ => cfg.extract.clone(),
            };
            // The ZT Scan keys, from the run's calibration (`--q1-cal`), as `mumdia run` sets them.
            stages::q1frag::configure_extract(&cfg, q1_cal.as_deref(), &mut ext_cfg)?;
            stages::extract::run(stages::extract::ExtractParams {
                precursor_span: None,
                fragment_offset,
                sibling_bands: 1,
                // Standalone: the windows come from the named file, which is this stage's
                // contract; only the orchestrators hand them over in memory.
                rt_windows: None,
                // The per-point 1/K0 of the traces, for the ion-mobility feature family and
                // for a `mumdia retrace` to follow (`retrace.enabled`), resolved on the
                // spectra's own record.
                trace_pad: None,
                retrace_skeleton: None,
                library: None,
                chrom_im: {
                    let has_im = mumdia::instrument::spectra_has_im(&ms2);
                    cfg.features.im_features.on(has_im) || (cfg.retrace.enabled && has_im)
                },
                // Standalone: this invocation decodes the run itself.
                scans: None,
                ms2: &ms2,
                library_precursors: &lib_precursors,
                library_fragments: &lib_fragments,
                run_windows: &run_windows,
                ms1: ms1.as_deref(),
                mass_cal: mass_cal.as_deref(),
                out_psms: &out_psms,
                out_chrom: &out_chromatograms,
                restrict_candidates: restrict_candidates.as_deref(),
                cfg: &ext_cfg,
                config_hash: &ch,
            })?;
        }
        Cmd::Retrace {
            raw,
            chromatograms,
            psms_extracted,
            run_windows,
            lib_precursors,
            mass_cal,
            out,
            out_psms,
            config,
        } => {
            let cfg = load_config(&config)?;
            let ch = mumdia_io::hash::blake3_str(&cfg.canonical_json());
            stages::retrace::run_hashed(stages::retrace::RetraceParams {
                raw: &raw,
                chromatograms: &chromatograms,
                psms_extracted: &psms_extracted,
                out_psms: out_psms.as_deref().unwrap_or(&psms_extracted),
                run_windows: &run_windows,
                library_precursors: &lib_precursors,
                mass_cal: mass_cal.as_deref(),
                extract: &cfg.extract,
                out: &out,
                cfg: &cfg.retrace,
                config_hash: &ch,
                ms1_denoise: cfg.convert.tdf_ms1_denoise,
            })?;
        }
        Cmd::Localise {
            psms_scored,
            spectra_ms2,
            mass_cal,
            psms_extracted,
            source,
            fasta,
            out,
            experiment_dir,
            out_dir,
            sources,
            config,
        } => {
            let cfg = load_config(&config)?;
            let ch = mumdia_io::hash::blake3_str(&cfg.canonical_json());
            if let Some(exp) = experiment_dir {
                localise_experiment_dir(
                    &exp,
                    out_dir.as_deref(),
                    &sources,
                    fasta.as_deref(),
                    &cfg,
                    &ch,
                )?;
            } else {
                let (Some(psms_scored), Some(spectra_ms2), Some(out)) =
                    (psms_scored, spectra_ms2, out)
                else {
                    anyhow::bail!("localise needs --psms-scored, --spectra-ms2 and --out, or --experiment-dir");
                };
                let s = stages::localise::run(stages::localise::LocaliseParams {
                    scored: &psms_scored,
                    spectra_ms2: &spectra_ms2,
                    mass_cal: mass_cal.as_deref(),
                    psms_extracted: psms_extracted.as_deref(),
                    source,
                    out: &out,
                    cfg: &cfg.localise,
                    variable_mods: &cfg.peptidoforms.variable_mods,
                    fasta: fasta.as_deref(),
                    n_term_met_excision: cfg.digest.n_term_met_excision,
                    fallback_tol_ppm: cfg.extract.frag_tol_ppm,
                    config_hash: &ch,
                })?;
                println!(
                    "MuMDIA localise: {} rows, {} peaks, {} of {} target peaks with a choice \
                 localised at temperature {:.3}, {} isomer groups at isomer_group_q <= \
                 0.01\n  {out}",
                    s.rows,
                    s.peaks,
                    s.localised_target_peaks,
                    s.ambiguous_target_peaks,
                    s.temperature,
                    s.isomer_groups_at_1pct
                );
            }
        }
        Cmd::Mobilogram {
            run_dir,
            candidates,
            json: _,
            out,
            frames,
            bin,
            peak_rank,
            rt,
            raw,
            psms_extracted,
            chromatograms,
            run_windows,
            mass_cal,
            config,
        } => {
            use stages::mobilogram;
            let cfg = match &config {
                Some(_) => Some(load_config(&config)?),
                None => None,
            };
            let m = mobilogram::run(mobilogram::MobilogramParams {
                run_dir: run_dir.as_deref(),
                raw: raw.as_deref(),
                psms_extracted: psms_extracted.as_deref(),
                chromatograms: chromatograms.as_deref(),
                run_windows: run_windows.as_deref(),
                mass_cal: mass_cal.as_deref(),
                config: cfg,
                candidates: &candidates,
                peak_rank,
                rt,
                frames,
                bin,
            })?;
            match out {
                Some(o) if o.to_ascii_lowercase().ends_with(".json") => {
                    mumdia_io::json::write_json(&o, &m)?
                }
                Some(o) => {
                    mobilogram::write_parquet(&m, &o)?;
                }
                None => println!("{}", serde_json::to_string(&m)?),
            }
        }
        Cmd::Features {
            psms_extracted,
            chromatograms,
            seed_psms,
            out,
            out_pin,
            q1_cal,
            config,
        } => {
            let cfg = load_config(&config)?;
            // `features.q1_consistency` reads the decisions against the run's tolerances.
            let q1_tolerances = match (&q1_cal, cfg.features.q1_consistency.on()) {
                (Some(cal), _) => Some(stages::q1frag::read_model(cal)?.tolerances),
                (None, true) => anyhow::bail!(
                    "features.q1_consistency needs the run's cal.json with its Q1 \
                     calibration: pass --q1-cal"
                ),
                (None, false) => None,
            };
            stages::features::run(stages::features::FeaturesParams {
                psms: &psms_extracted,
                chromatograms: &chromatograms,
                seed: seed_psms.as_deref(),
                out: &out,
                out_pin: &out_pin,
                cfg: &cfg.features,
                q1_tolerances,
            })?;
        }
        Cmd::Prescan {
            ms2,
            isolation_windows,
            lib_precursors,
            run_windows,
            out,
            config,
        } => {
            let cfg = load_config(&config)?;
            let ch = mumdia_io::hash::blake3_str(&cfg.canonical_json());
            stages::prescan::run(stages::prescan::PrescanParams {
                ms2: &ms2,
                isolation_windows: &isolation_windows,
                library_precursors: &lib_precursors,
                run_windows: &run_windows,
                out: &out,
                cfg: &cfg.prescan,
                config_hash: &ch,
            })?;
        }
        Cmd::Prescreen {
            ms2,
            lib_precursors,
            run_windows,
            out,
            config,
            preset,
            target,
            write_scores,
            tags_only,
        } => {
            let mut cfg = load_config(&config)?;
            if let Some(p) = preset {
                cfg.prescreen.preset = serde_json::from_value(serde_json::Value::String(p.clone()))
                    .map_err(|_| anyhow::anyhow!("--preset '{p}' is not a prescreen preset"))?;
            }
            if let Some(t) = target {
                cfg.prescreen.preset = mumdia_core::config::PrescreenPreset::Custom;
                cfg.prescreen.target = t;
            }
            cfg.prescreen.write_scores |= write_scores;
            cfg.validate()?;
            if mumdia::instrument::spectra_has_im(&ms2) {
                anyhow::bail!(
                    "{ms2} was converted from a diaPASEF .d and carries 1/K0; the prescreen \
                     groups spectra by m/z window only and does not support it yet"
                );
            }
            let ch = mumdia_io::hash::blake3_str(&cfg.canonical_json());
            stages::prescreen::run(stages::prescreen::PrescreenParams {
                ms2: &ms2,
                library_precursors: &lib_precursors,
                run_windows: run_windows.as_deref(),
                out: &out,
                config: &cfg,
                config_hash: &ch,
                tags_only,
            })?;
        }
        Cmd::Compete {
            features,
            out,
            config,
        } => {
            let cfg = load_config(&config)?;
            stages::compete::run(stages::compete::CompeteParams {
                features: &features,
                out: &out,
                cfg: &cfg.compete,
                features_hash: None,
            })?;
        }
        Cmd::Pool {
            groups_dir,
            out_dir,
            psms,
        } => {
            // `.` for a bare `--groups-dir groups`: its `parent()` is the empty path, and
            // "{out_dir}/{name}" was then a file in the filesystem root.
            let out_dir = match &out_dir {
                Some(d) => std::path::PathBuf::from(d),
                None => mumdia_io::parent_or_dot(std::path::Path::new(&groups_dir)).to_path_buf(),
            };
            let bands = complete_bands(&groups_dir, psms)?;
            let out = |n: &str| out_dir.join(n).to_string_lossy().into_owned();
            let (op, oc, ok) = (
                out("psms_extracted.parquet"),
                out("chromatograms.parquet"),
                out("psms_competed.parquet"),
            );
            let stats = stages::pool::run(stages::pool::PoolParams {
                bands: &bands,
                out_psms: psms.then_some(op.as_str()),
                out_chromatograms: Some(&oc),
                out_losers: None,
                out_competed: Some(ok.as_str()),
                // The band directories carry no plan here, so the pool looks.
                bands_disjoint: false,
            })?;
            // The competed table's schema companion names the classifier's columns; every
            // band wrote the same one, so the first band's is the pool's, as at the end of
            // a grouped run. Without it `rescore` cannot read the pooled table's features.
            let schema = format!("{}.schema.json", bands[0].competed);
            if std::path::Path::new(&schema).exists() {
                std::fs::copy(&schema, format!("{ok}.schema.json"))
                    .with_context(|| format!("copying {schema} beside the pooled table"))?;
            }
            println!(
                "pooled {} bands: {} competed rows, {} chromatogram rows, {} overlap \
                 duplicates removed{}",
                bands.len(),
                stats.competed,
                stats.chromatograms,
                stats.duplicates,
                if psms {
                    format!(", {} extracted rows", stats.psms)
                } else {
                    String::new()
                }
            );
        }
        Cmd::Audit {
            lib_precursors,
            psms_extracted,
            competed,
            psms_scored,
            out,
            q,
            run_id,
            entrapment_substr,
        } => {
            stages::audit::run(stages::audit::AuditParams {
                library_precursors: &lib_precursors,
                psms: &psms_extracted,
                competed: &competed,
                scored: &psms_scored,
                out: &out,
                q_threshold: q,
                run_id: &run_id,
                entrapment_substr: &entrapment_substr,
            })?;
        }
        Cmd::Rescore {
            competed,
            out,
            work_dir,
            config,
            lib_fragments,
            isolation_windows,
            psms_extracted,
        } => {
            let cfg = load_config(&config)?;
            let ch = mumdia_io::hash::blake3_str(&cfg.canonical_json());
            let work_dir =
                work_dir.unwrap_or_else(|| stages::rescore::sidecar_work_dir("sidecar_work"));
            stages::rescore::run(stages::rescore::RescoreParams {
                competed: &competed,
                sources: None,
                out: &out,
                work_dir: &work_dir,
                script_dir: &cfg.predict_frag.sidecar_script_dir,
                cfg: &cfg.rescore,
                config_hash: &ch,
                shadow: lib_fragments.as_deref().map(|lf| {
                    stages::shadow::ShadowInputs::new(lf, &isolation_windows)
                        .with_psms_extracted(&psms_extracted)
                }),
            })?;
        }
        Cmd::Run {
            fasta,
            mzml,
            condition,
            out_dir,
            lib_precursors,
            lib_fragments,
            lib_annotations,
            config,
            profile,
            max_spectra,
            top_peaks_ms2,
            retain,
        } => {
            let mut cfg = load_search_config(&config)?;
            if let Some(pf) = &profile {
                cfg.apply_profile(pf)?;
            }
            if let Some(r) = retain {
                cfg.output.retain = r.into();
            }
            // Refused before a vendor file is converted, which can take minutes per file;
            // the orchestrator checks again for its library callers.
            stages::rt_health::refuse_native_predictors(
                &cfg,
                fasta.is_some() && lib_precursors.is_none(),
                "run",
            )?;
            refuse_before_conversion(
                &cfg,
                &mzml,
                fasta.as_deref(),
                lib_precursors.as_deref(),
                lib_fragments.as_deref(),
            )?;
            // Vendor files are converted to mzML before anything else happens, so every
            // stage below sees mzML; an mzML path passes through untouched. Several vendor
            // files convert concurrently, `convert.parallel_conversions` at a time.
            let converted_from = mzml.clone();
            let mzml = mumdia::raw::ensure_mzml_all(
                &mzml,
                &cfg.convert,
                Some(std::path::Path::new(&out_dir)),
            )?;
            let converted_mzml = mumdia::raw::converted_paths(&converted_from, &mzml);
            if mzml.len() > 1 {
                // Files provided together are rescored together. Searching them one by
                // one would give N unrelated FDR estimates and count a peptide found in
                // three files three times; pooling is the default and the separate
                // searches are the opt-in (`run` once per file).
                tracing::info!(
                    runs = mzml.len(),
                    "run: several --mzml given; searching them as one pooled experiment \
                     (run-experiment: combined rescore, per-run quant, cross-run LFQ)"
                );
                stages::run_experiment::run(stages::run_experiment::RunExperimentParams {
                    config: &cfg,
                    config_path: config.as_deref(),
                    fasta: fasta.as_deref(),
                    mzmls: &mzml,
                    run_names: None,
                    conditions: (!condition.is_empty()).then_some(condition.as_slice()),
                    inputs: &converted_from,
                    out_dir: &out_dir,
                    lib_precursors: lib_precursors.as_deref(),
                    lib_fragments: lib_fragments.as_deref(),
                    lib_annotations: lib_annotations.as_deref(),
                    max_spectra,
                    top_peaks_ms2,
                    converted_mzml: &converted_mzml,
                })?;
            } else {
                if !condition.is_empty() {
                    tracing::warn!(
                        "run: --condition is ignored with a single --mzml; conditions group \
                         the runs of an experiment"
                    );
                }
                stages::run::run(stages::run::RunParams {
                    config: &cfg,
                    config_path: config.as_deref(),
                    fasta: fasta.as_deref(),
                    mzml: &mzml[0],
                    out_dir: &out_dir,
                    lib_precursors: lib_precursors.as_deref(),
                    lib_fragments: lib_fragments.as_deref(),
                    lib_annotations: lib_annotations.as_deref(),
                    max_spectra,
                    top_peaks_ms2,
                    converted_mzml: &converted_mzml,
                })?;
            }
        }
        Cmd::RunExperiment {
            fasta,
            mzml,
            run_names,
            condition,
            sample_sheet,
            out_dir,
            lib_precursors,
            lib_fragments,
            lib_annotations,
            config,
            profile,
            max_spectra,
            top_peaks_ms2,
            retain,
        } => {
            let mut cfg = load_search_config(&config)?;
            if let Some(pf) = &profile {
                cfg.apply_profile(pf)?;
            }
            if let Some(r) = retain {
                cfg.output.retain = r.into();
            }
            stages::rt_health::refuse_native_predictors(
                &cfg,
                fasta.is_some() && lib_precursors.is_none(),
                "run-experiment",
            )?;
            let sheet = sample_sheet
                .as_deref()
                .map(mumdia::sample_sheet::read)
                .transpose()?;
            let inputs =
                mumdia::sample_sheet::resolve(&mzml, &run_names, &condition, sheet.as_deref())?;
            let (mzml, run_names, conditions) = (inputs.mzml, inputs.run_names, inputs.conditions);
            refuse_before_conversion(
                &cfg,
                &mzml,
                fasta.as_deref(),
                lib_precursors.as_deref(),
                lib_fragments.as_deref(),
            )?;
            let converted_from = mzml.clone();
            let mzml = mumdia::raw::ensure_mzml_all(
                &mzml,
                &cfg.convert,
                Some(std::path::Path::new(&out_dir)),
            )?;
            let converted_mzml = mumdia::raw::converted_paths(&converted_from, &mzml);
            stages::run_experiment::run(stages::run_experiment::RunExperimentParams {
                config: &cfg,
                config_path: config.as_deref(),
                fasta: fasta.as_deref(),
                mzmls: &mzml,
                run_names: run_names.as_deref(),
                conditions: conditions.as_deref(),
                inputs: &converted_from,
                out_dir: &out_dir,
                lib_precursors: lib_precursors.as_deref(),
                lib_fragments: lib_fragments.as_deref(),
                lib_annotations: lib_annotations.as_deref(),
                max_spectra,
                top_peaks_ms2,
                converted_mzml: &converted_mzml,
            })?;
        }
        Cmd::BuildLibrary {
            fasta,
            out_dir,
            config,
            profile,
            ion_mobility,
        } => {
            let mut cfg = load_config(&config)?;
            if let Some(pf) = &profile {
                cfg.apply_profile(pf)?;
            }
            stages::library_build::run(stages::library_build::BuildLibraryParams {
                config: &cfg,
                config_path: config.as_deref(),
                fasta: &fasta,
                out_dir: &out_dir,
                ion_mobility: ion_mobility == OnOff::On,
            })?;
        }
        Cmd::Quant {
            psms_scored,
            chromatograms,
            overlap_losers,
            out_peptide,
            out_protein,
            out_fragment,
            out_peak_bounds,
            out_quant_fragments,
            export_cross_run,
            cross_run_from,
            cross_run_pattern_from,
            psms_extracted,
            spectra_ms2,
            config,
        } => {
            let cfg = load_config(&config)?;
            let ch = mumdia_io::hash::blake3_str(&cfg.canonical_json());
            let q1 = if cfg.quant.q1_fragments {
                match (&psms_extracted, &spectra_ms2) {
                    (Some(pe), Some(sp)) => Some(stages::q1quant::Q1QuantInputs {
                        psms_extracted: Some(pe),
                        spectra_ms2: sp,
                    }),
                    _ => anyhow::bail!(
                        "quant.q1_fragments needs --psms-extracted (the run's psms_extracted \
                         v6) and --spectra-ms2 (its spectra_ms2 v3)"
                    ),
                }
            } else if cfg.quant.q1_cycles() > 0 {
                match &spectra_ms2 {
                    Some(sp) => Some(stages::q1quant::Q1QuantInputs {
                        psms_extracted: None,
                        spectra_ms2: sp,
                    }),
                    None => anyhow::bail!(
                        "quant.q1_cycle_halfwidth needs --spectra-ms2 (the run's spectra_ms2, \
                         whose Q1 sweep gives each sample its cycle)"
                    ),
                }
            } else {
                if psms_extracted.is_some() || spectra_ms2.is_some() {
                    tracing::warn!(
                        "quant: --psms-extracted and --spectra-ms2 are read only under \
                         quant.q1_fragments or quant.q1_cycle_halfwidth, which this \
                         configuration leaves off"
                    );
                }
                None
            };
            let cross_run = if cross_run_from.is_empty() {
                None
            } else {
                if !cfg.quant.needs_cross_run_fit() {
                    anyhow::bail!(
                        "--cross-run-from was given, but the configuration asks for no \
                         cross-run fit: set quant.fragment_selection = cross_run, \
                         pattern_fit or pattern_profile, \
                         quant.baseline_source = experiment or \
                         quant.fixed_scan_halfwidth_scale > 0"
                    );
                }
                let mut fit = stages::quant::fit_cross_run(&cross_run_from, &cfg.quant)?;
                if !cross_run_pattern_from.is_empty() {
                    if !cfg.quant.fragment_selection.uses_pattern_fit() {
                        anyhow::bail!(
                            "--cross-run-pattern-from refits the pattern dispersion, and \
                             quant.fragment_selection is not pattern_fit or pattern_profile"
                        );
                    }
                    fit.pattern = stages::quant_pattern::fit_pattern(&cross_run_pattern_from)?;
                }
                Some(fit)
            };
            let losers = match &overlap_losers {
                Some(path) => stages::pool::read_losers(path, &chromatograms)?,
                None => vec![Vec::new(); chromatograms.len()],
            };
            let tables: Vec<stages::quant::ChromTable> = chromatograms
                .iter()
                .zip(losers)
                .map(|(path, drop)| stages::quant::ChromTable {
                    path: path.clone(),
                    drop,
                })
                .collect();
            stages::quant::run(stages::quant::QuantParams {
                psms_scored: &psms_scored,
                chromatograms: &tables,
                out_peptide: Some(&out_peptide),
                out_protein: Some(&out_protein),
                out_fragment: out_fragment.as_deref(),
                out_peak_bounds: out_peak_bounds.as_deref(),
                out_quant_fragments: out_quant_fragments.as_deref(),
                cfg: &cfg.quant,
                config_hash: &ch,
                cross_run: cross_run.as_ref(),
                export_cross_run,
                first_pass_ids: None,
                q1,
            })?;
        }
        Cmd::QuantLfq {
            inputs,
            method,
            normalize,
            quantity_column,
            condition,
            size_factors_out,
            out,
        } => {
            let by_fragment = method.eq_ignore_ascii_case("directlfq");
            if !by_fragment && !method.eq_ignore_ascii_case("maxlfq") {
                anyhow::bail!("--method must be maxlfq or directlfq (got {method})");
            }
            let norm =
                mumdia_core::config::NormalizeMethod::from_token(&normalize).ok_or_else(|| {
                    anyhow::anyhow!(
                        "--normalize must be median_ratio, median, or none (got {normalize})"
                    )
                })?;
            let conditions: Vec<Option<String>> = if condition.is_empty() {
                vec![None; inputs.len()]
            } else {
                if condition.len() != inputs.len() {
                    anyhow::bail!(
                        "--condition has {} entries for {} --inputs; give one per input",
                        condition.len(),
                        inputs.len()
                    );
                }
                for c in &condition {
                    if let Some(why) = mumdia_core::config::condition_label_problem(c) {
                        anyhow::bail!("--condition {c:?} is not usable: {why}");
                    }
                }
                condition
                    .iter()
                    .map(|c| Some(c.trim().to_string()))
                    .collect()
            };
            let groups = (!condition.is_empty())
                .then(|| stages::run_experiment::condition_groups(&conditions));
            let (_, factors) = mumdia::quant_lfq::run_lfq_combine_grouped(
                &inputs,
                by_fragment,
                norm,
                groups.as_deref(),
                &quantity_column,
                &out,
            )?;
            if let Some(path) = &size_factors_out {
                let runs: Vec<String> = (0..inputs.len()).map(|i| i.to_string()).collect();
                mumdia::quant_lfq::write_size_factors_tsv(path, &runs, &conditions, &factors)?;
            }
        }
        Cmd::QuantNormalise {
            inputs,
            outputs,
            shifts_out,
            config,
        } => {
            let mut cfg = load_config(&config)?;
            if cfg.quant.normalisation.is_off() {
                cfg.quant.normalisation = mumdia_core::config::CrossRunNormalisation::StableSet;
            }
            let ch = mumdia_io::hash::blake3_str(&cfg.canonical_json());
            stages::quant_norm::run(stages::quant_norm::NormaliseParams {
                inputs: &inputs,
                outputs: &outputs,
                shifts_out: &shifts_out,
                cfg: &cfg.quant,
                config_hash: &ch,
            })?;
        }
        Cmd::Inspect { artifact } => {
            print!("{}", mumdia_io::inspect(&artifact)?);
        }
        Cmd::PeakCensus {
            mzml,
            max_spectra,
            config,
        } => {
            // The census exists to size `--top-peaks-ms2` for a run, so it has to accept
            // the same inputs a run does. There is no output directory here, so a vendor
            // file in an unwritable directory is an error rather than a conversion into
            // somewhere arbitrary.
            let cfg = load_config(&config)?;
            // A diaPASEF `.d` passes through unconverted and is counted natively.
            let mzml = mumdia::raw::ensure_mzml(&mzml, &cfg.convert, None)?;
            let tdf = stages::convert::TdfParams::from_config(&cfg.convert);
            println!(
                "{}",
                serde_json::to_string_pretty(&peak_census(&mzml, max_spectra, &tdf)?)?
            );
        }
        Cmd::Report {
            psms_scored,
            experiment_dir,
            out_dir,
            peptide_quant,
            protein_quant,
            localisation,
            fasta,
            protein_annotations,
            q,
            config,
        } => {
            // Precedence: an explicit --q, then quant.q_threshold from --config, then
            // the historical 0.01. Reading the config is what stops a standalone report
            // silently disagreeing with the `run` that produced the same table.
            let q = match q {
                Some(v) => v,
                None => match &config {
                    Some(_) => load_config_raw(&config)?.quant.q_threshold,
                    None => 0.01,
                },
            };
            if let Some(exp) = experiment_dir {
                // Everything the report needs is named in the experiment manifest, so the
                // user points at the directory rather than at four files.
                let (manifest_path, m) = read_experiment_manifest(&exp)?;
                let e = &m["experiment"];
                let strs = |key: &str| manifest_strs(&manifest_path, &m, key);
                // Every file the manifest names is looked for where it was recorded and
                // then under `exp`, so a moved or renamed experiment still reports.
                let here = |p: &str| in_experiment_dir(&exp, p);
                let heres = |v: Vec<String>| v.iter().map(|p| here(p)).collect::<Vec<_>>();
                let runs = strs("runs")?;
                let peptide_quants = heres(strs("peptide_quants")?);
                let scored = here(
                    e.get("scored_for_quant")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| {
                            anyhow::anyhow!("{manifest_path}: experiment.scored_for_quant missing")
                        })?,
                );
                let lfq = e.get("lfq").and_then(|v| v.as_str()).map(here);
                // The run's localisation tables, when the `localise` stage ran.
                let loc_tables = heres(strs("localisation").unwrap_or_default());
                // The experiment-level table, when the runs were combined.
                let loc_experiment = e
                    .get("localisation_experiment")
                    .and_then(|v| v.as_str())
                    .map(here);
                // The protein annotations: --protein-annotations, else the table the
                // manifest names, else one in the directory (an experiment from before the
                // manifest named it). None of them leaves the annotation cells empty.
                let annotations = match protein_annotations.clone() {
                    Some(a) => Some(a),
                    None => e
                        .get("protein_annotations")
                        .and_then(|v| v.as_str())
                        .map(here)
                        .or_else(|| {
                            let b = std::path::Path::new(&exp)
                                .join(mumdia::protein_annotations::FILE_NAME);
                            b.is_file().then(|| b.display().to_string())
                        }),
                };
                if annotations.is_none() {
                    tracing::warn!(
                        "report: no protein annotations (no --protein-annotations, none named by \
                         {manifest_path} and no {} in {exp}), so the protein_ids, protein_names \
                         and genes columns are empty; pass --protein-annotations with a protein \
                         annotation table or an annotated library precursor table",
                        mumdia::protein_annotations::FILE_NAME
                    );
                }
                let out = out_dir.unwrap_or_else(|| exp.clone());
                std::fs::create_dir_all(&out)?;
                let pep = format!("{out}/peptides.tsv");
                let prot = format!("{out}/proteins.tsv");
                let prec = format!("{out}/precursors.tsv");
                let sites = format!("{out}/sites.tsv");
                let loc = (!loc_tables.is_empty()).then(|| stages::report::Localisation {
                    tables: &loc_tables,
                    experiment: loc_experiment.as_deref(),
                    fasta: fasta.as_deref(),
                    out_sites: &sites,
                });
                // The cross-run precursor matrix beside the protein matrix; an experiment
                // from before it has none, and precursors.tsv then has no normalised_<run>.
                let prec_lfq = lfq
                    .as_deref()
                    .and_then(mumdia::quant_lfq::precursor_lfq_sibling);
                let counts = stages::report::run_experiment(
                    stages::report::ExperimentReportParams {
                        scored: &scored,
                        run_names: &runs,
                        peptide_quants: &peptide_quants,
                        protein_lfq: lfq.as_deref(),
                        precursor_lfq: prec_lfq.as_deref(),
                        out_peptides: &pep,
                        out_proteins: &prot,
                        out_precursors: Some(&prec),
                        q_threshold: q,
                        protein_annotations: annotations.as_deref(),
                    },
                    loc.as_ref(),
                )?;
                let (n_pep, n_prot) = (counts.peptide_rows, counts.protein_groups);
                println!(
                    "MuMDIA: {n_pep} precursors, {n_prot} protein groups at experiment-wide \
                     q <= {q} over {} runs\n  {pep}\n  {prot}",
                    runs.len()
                );
                if let Some(n) = counts.precursor_rows {
                    println!(
                        "MuMDIA: {n} precursors at experiment-wide precursor_q <= {q}\n  {prec}"
                    );
                }
            } else {
                let psms_scored = psms_scored.expect("clap: required unless --experiment-dir");
                let out_dir = out_dir.expect("clap: required unless --experiment-dir");
                std::fs::create_dir_all(&out_dir)?;
                let pep = format!("{out_dir}/peptides.tsv");
                let prot = format!("{out_dir}/proteins.tsv");
                let prec = format!("{out_dir}/precursors.tsv");
                let sites = format!("{out_dir}/sites.tsv");
                let loc_tables: Vec<String> = localisation.into_iter().collect();
                // --protein-annotations, else the table `run` left beside the scored table.
                let annotations = protein_annotations.clone().or_else(|| {
                    let b = mumdia::protein_annotations::beside(&psms_scored);
                    b.is_file().then(|| b.display().to_string())
                });
                if annotations.is_none() {
                    tracing::warn!(
                        "report: no protein annotations (no --protein-annotations and no {} \
                         beside {psms_scored}), so the protein_ids, protein_names and genes \
                         columns are empty; pass --protein-annotations with a protein \
                         annotation table or an annotated library precursor table",
                        mumdia::protein_annotations::FILE_NAME
                    );
                }
                let loc = (!loc_tables.is_empty()).then(|| stages::report::Localisation {
                    tables: &loc_tables,
                    experiment: None,
                    fasta: fasta.as_deref(),
                    out_sites: &sites,
                });
                let counts = stages::report::run(
                    stages::report::ReportParams {
                        scored: &psms_scored,
                        peptide_quant: peptide_quant.as_deref(),
                        protein_quant: protein_quant.as_deref(),
                        out_peptides: &pep,
                        out_proteins: &prot,
                        out_precursors: Some(&prec),
                        q_threshold: q,
                        protein_annotations: annotations.as_deref(),
                    },
                    loc.as_ref(),
                )?;
                let (n_pep, n_prot) = (counts.peptide_rows, counts.protein_groups);
                println!(
                    "MuMDIA: {n_pep} peptides, {n_prot} protein groups at q <= {q}\n  {pep}\n  {prot}"
                );
                if let Some(n) = counts.precursor_rows {
                    println!("MuMDIA: {n} precursors at precursor_q <= {q}\n  {prec}");
                }
            }
        }
        Cmd::Cache {
            action,
            config,
            json,
        } => {
            // The raw loader, as `doctor`: the cache settings do not need interpreters.
            let cfg = load_config_raw(&config)?;
            let dirs = mumdia::cache::dirs_of(&cfg);
            match action {
                CacheAction::Show => {
                    let rep = mumdia::cache::report(&cfg);
                    if json {
                        println!("{}", serde_json::to_string_pretty(&rep)?);
                    } else {
                        print_caches(&rep);
                    }
                }
                CacheAction::Prune => {
                    let r = mumdia::cache::enforce_budget(&dirs, mumdia::cache::budget());
                    if json {
                        println!("{}", serde_json::to_string_pretty(&r)?);
                    } else {
                        println!(
                            "removed {} entries ({}) and {} of leftovers; {} entries ({}) kept{}",
                            r.evicted.entries,
                            gib(r.evicted.bytes),
                            gib(r.leftovers_freed),
                            r.kept.entries,
                            gib(r.kept.bytes),
                            if r.over_budget {
                                "; still above the bound, because the rest was used within \
                                 the last hour"
                            } else {
                                ""
                            }
                        );
                    }
                }
                CacheAction::Clear => {
                    let r = mumdia::cache::clear(&dirs);
                    if json {
                        println!("{}", serde_json::to_string_pretty(&r)?);
                    } else {
                        println!(
                            "removed {} entries, {} in all",
                            r.removed.entries,
                            gib(r.removed.bytes)
                        );
                        for f in &r.failed {
                            println!("  could not remove {f}");
                        }
                    }
                    if !r.failed.is_empty() {
                        anyhow::bail!(
                            "{} cache entries could not be removed; close the runs using them \
                             and try again",
                            r.failed.len()
                        );
                    }
                }
            }
        }
        Cmd::Doctor {
            config,
            json,
            no_import_check,
            out_dir,
        } => {
            // Deliberately the raw loader: doctor must be able to diagnose a
            // configuration whose interpreters do not resolve, so it cannot go
            // through the resolving loader that would bail first.
            let cfg = load_config_raw(&config)?;
            let import_check = !no_import_check
                && std::env::var("MUMDIA_DOCTOR_IMPORT_CHECK").map_or(true, |v| v.trim() != "0");
            let report = doctor_report(&cfg, config.as_deref(), import_check, out_dir.as_deref());
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_doctor(&report);
            }
            if !report.ok {
                anyhow::bail!("this configuration cannot run as it stands; see the report above");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    /// The verbosity flags have to keep working after the subcommand as well as
    /// before it, which is what `global = true` buys and what a user will type.
    #[test]
    fn global_flags_parse_on_either_side_of_the_subcommand() {
        let a = Cli::parse_from(["mumdia", "--threads", "8", "doctor"]);
        let b = Cli::parse_from(["mumdia", "doctor", "--threads", "8"]);
        assert_eq!(a.threads, Some(8));
        assert_eq!(b.threads, Some(8));
        assert!(matches!(a.cmd, Cmd::Doctor { .. }));
        // The storage flags are global too.
        let c = Cli::parse_from(["mumdia", "doctor", "--cache-dir", "c", "--temp-dir", "t"]);
        let d = Cli::parse_from(["mumdia", "--cache-dir", "c", "--temp-dir", "t", "doctor"]);
        for x in [c, d] {
            assert_eq!(x.cache_dir.as_deref(), Some("c"));
            assert_eq!(x.temp_dir.as_deref(), Some("t"));
        }
    }

    #[test]
    fn log_filter_maps_the_verbosity_flags() {
        let f = |args: &[&str]| {
            let mut v = vec!["mumdia"];
            v.extend_from_slice(args);
            v.push("doctor");
            Cli::parse_from(v).log_filter()
        };
        // Nothing given: leave RUST_LOG in charge.
        assert_eq!(f(&[]), None);
        assert_eq!(f(&["-v"]), Some("debug".to_string()));
        assert_eq!(f(&["-vv"]), Some("trace".to_string()));
        assert_eq!(f(&["-vvv"]), Some("trace".to_string()));
        assert_eq!(f(&["-q"]), Some("warn".to_string()));
        // An explicit level wins over the counted flags, and a full RUST_LOG
        // filter passes through unchanged.
        assert_eq!(
            f(&["-vv", "--log-level", "error"]),
            Some("error".to_string())
        );
        assert_eq!(
            f(&["--log-level", "mumdia=debug,extract=trace"]),
            Some("mumdia=debug,extract=trace".to_string())
        );
        // -q and -v contradict each other, so they are rejected rather than
        // silently ordered.
        assert!(Cli::try_parse_from(["mumdia", "-q", "-v", "doctor"]).is_err());
    }

    #[test]
    fn threads_must_be_at_least_one() {
        let err = apply_threads(Some(0)).unwrap_err().to_string();
        assert!(err.contains("--threads"), "{err}");
        // `None` is always fine and must not touch the global pool.
        assert!(apply_threads(None).is_ok());
    }

    use clap::Parser;

    #[test]
    fn conversion_caps_default_to_uncapped() {
        let cli = Cli::try_parse_from([
            "mumdia",
            "convert",
            "--mzml",
            "run.mzML",
            "--out-dir",
            "spectra",
        ])
        .unwrap();
        match cli.cmd {
            Cmd::Convert {
                top_peaks_ms2,
                top_peaks_ms1,
                ..
            } => {
                assert_eq!(top_peaks_ms2, 0);
                assert_eq!(top_peaks_ms1, 0);
            }
            _ => panic!("expected convert command"),
        }

        let cli = Cli::try_parse_from([
            "mumdia",
            "run",
            "--fasta",
            "proteome.fasta",
            "--mzml",
            "run.mzML",
            "--out-dir",
            "out",
        ])
        .unwrap();
        match cli.cmd {
            Cmd::Run { top_peaks_ms2, .. } => assert_eq!(top_peaks_ms2, 0),
            _ => panic!("expected run command"),
        }
    }

    #[test]
    fn explicit_conversion_cap_is_preserved() {
        let cli = Cli::try_parse_from([
            "mumdia",
            "convert",
            "--mzml",
            "run.mzML",
            "--out-dir",
            "spectra",
            "--top-peaks-ms2",
            "300",
        ])
        .unwrap();
        match cli.cmd {
            Cmd::Convert { top_peaks_ms2, .. } => assert_eq!(top_peaks_ms2, 300),
            _ => panic!("expected convert command"),
        }
    }
    /// `build-library` needs no spectra, and builds for spectra without ion mobility unless
    /// asked.
    #[test]
    fn build_library_takes_a_fasta_and_no_spectra() {
        let cli = Cli::try_parse_from([
            "mumdia",
            "build-library",
            "--fasta",
            "x.fasta",
            "--out-dir",
            "lib",
        ])
        .unwrap();
        match cli.cmd {
            Cmd::BuildLibrary {
                ion_mobility,
                config,
                ..
            } => {
                assert_eq!(ion_mobility, OnOff::Off);
                assert_eq!(config, None);
            }
            _ => panic!("expected build-library"),
        }
        let cli = Cli::try_parse_from([
            "mumdia",
            "build-library",
            "--fasta",
            "x.fasta",
            "--out-dir",
            "lib",
            "--ion-mobility",
            "on",
        ])
        .unwrap();
        assert!(matches!(
            cli.cmd,
            Cmd::BuildLibrary {
                ion_mobility: OnOff::On,
                ..
            }
        ));
        assert!(Cli::try_parse_from(["mumdia", "build-library", "--out-dir", "lib"]).is_err());
        assert!(Cli::try_parse_from([
            "mumdia",
            "build-library",
            "--fasta",
            "x.fasta",
            "--out-dir",
            "lib",
            "--mzml",
            "run.mzML",
        ])
        .is_err());
    }

    #[test]
    fn doctor_imports_for_real_unless_asked_not_to() {
        let cli = Cli::try_parse_from(["mumdia", "doctor"]).unwrap();
        assert!(matches!(
            cli.cmd,
            Cmd::Doctor {
                no_import_check: false,
                ..
            }
        ));
        let cli = Cli::try_parse_from(["mumdia", "doctor", "--no-import-check", "--json"]).unwrap();
        assert!(matches!(
            cli.cmd,
            Cmd::Doctor {
                no_import_check: true,
                json: true,
                ..
            }
        ));
    }

    /// The JSON schema only grows: every field a consumer (the desktop application) read
    /// before the import check is still there with its old meaning, and the new ones sit
    /// beside them.
    #[test]
    fn the_doctor_json_keeps_its_fields_and_adds_the_import_check() {
        let rep = doctor_report(&Config::default(), None, false, None);
        let v = serde_json::to_value(&rep).unwrap();
        for k in [
            "ok",
            "scripts",
            "roles",
            "thermo",
            "msconvert",
            "caches",
            "import_check",
            "storage",
        ] {
            assert!(v.get(k).is_some(), "doctor --json lost `{k}`");
        }
        assert_eq!(v["import_check"], serde_json::json!(false));
        // The storage section: a verdict and one entry per location, each with the same
        // fields, the directory's own check when there is a directory.
        assert!(v["storage"]["ok"].is_boolean());
        let roles: Vec<&str> = v["storage"]["locations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|l| l["role"].as_str().unwrap())
            .collect();
        for r in ["sidecar", "temp", "cache_root", "models"] {
            assert!(roles.contains(&r), "no storage location `{r}`: {roles:?}");
        }
        for l in v["storage"]["locations"].as_array().unwrap() {
            for k in ["role", "status", "source", "dir", "detail"] {
                assert!(l.get(k).is_some(), "a storage location lost `{k}`: {l}");
            }
            if l["dir"].is_object() {
                for k in ["path", "exists", "writable", "error", "free_bytes", "notes"] {
                    assert!(l["dir"].get(k).is_some(), "a storage dir lost `{k}`: {l}");
                }
            }
        }
        // With --out-dir the output folder is checked too, and an unwritable one fails.
        let blocked =
            std::env::temp_dir().join(format!("mumdia_doctor_out_{}", std::process::id()));
        std::fs::write(&blocked, b"a file, not a folder").unwrap();
        let below = blocked.join("results");
        let rep = doctor_report(
            &Config::default(),
            None,
            false,
            Some(&below.to_string_lossy()),
        );
        let _ = std::fs::remove_file(&blocked);
        assert!(!rep.ok && !rep.storage.ok);
        assert!(rep
            .storage
            .locations
            .iter()
            .any(|l| l.role == "output" && l.status == "fail"));
        let role = &v["roles"][0];
        for k in [
            "wanted",
            "role",
            "field",
            "required",
            "status",
            "python",
            "provenance",
            "modules",
            "missing",
            "versions",
            "env_var",
            "warnings",
            "import_checked",
            "unloadable",
            "import_error",
            "hint",
        ] {
            assert!(role.get(k).is_some(), "a doctor role lost `{k}`: {role}");
        }
    }

    /// The case `find_spec` cannot see: every package is installed, and torch raises on
    /// import the way a torch without its Visual C++ runtime does. `doctor` must fail the
    /// role, name torch, carry the traceback and the hint, and say nothing of the kind
    /// under `--no-import-check`.
    #[cfg(unix)]
    #[test]
    fn doctor_fails_a_role_whose_torch_cannot_load() {
        use std::os::unix::fs::PermissionsExt;
        let Some(py) = ["python3", "python"].into_iter().find(|p| {
            std::process::Command::new(p)
                .args(["-c", "pass"])
                .output()
                .is_ok_and(|o| o.status.success())
        }) else {
            eprintln!("skipped: no Python interpreter on this host");
            return;
        };
        let dir = std::env::temp_dir().join(format!("mumdia-doctor-torch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let site = dir.join("site");
        for m in ["torch", "numpy", "pandas", "pyarrow"] {
            std::fs::create_dir_all(site.join(m)).unwrap();
            let body = if m == "torch" {
                "raise OSError(r'[WinError 1114] A dynamic link library (DLL) initialization \
                 routine failed. Error loading \"C:\\env\\torch\\lib\\c10.dll\" or one of its \
                 dependencies.')\n"
            } else {
                "__version__ = '0'\n"
            };
            std::fs::write(site.join(m).join("__init__.py"), body).unwrap();
        }
        // An "interpreter" whose packages are exactly the fakes above.
        let interp = dir.join("python");
        std::fs::write(
            &interp,
            format!(
                "#!/bin/sh\nPYTHONPATH='{}' PYTHONNOUSERSITE=1 exec {py} -S \"$@\"\n",
                site.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&interp, std::fs::Permissions::from_mode(0o755)).unwrap();

        let mut cfg = Config::default();
        cfg.rescore.classifier = mumdia_core::config::RescorerKind::NnTorch;
        cfg.rescore.python = Some(interp.display().to_string());

        let rescore = |rep: &DoctorReport| {
            let v = serde_json::to_value(rep).unwrap();
            v["roles"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["role"] == "rescore")
                .cloned()
                .unwrap()
        };

        let checked = doctor_report(&cfg, None, true, None);
        assert!(!checked.ok);
        let r = rescore(&checked);
        assert_eq!(
            r["missing"],
            serde_json::json!([]),
            "find_spec sees every package"
        );
        assert_eq!(r["status"], "fail", "{r}");
        assert_eq!(r["import_checked"], true);
        assert_eq!(r["unloadable"], serde_json::json!(["torch"]));
        assert!(r["import_error"]
            .as_str()
            .unwrap()
            .contains("WinError 1114"));
        assert_eq!(r["hint"], mumdia::python::VC_RUNTIME_HINT);

        let unchecked = doctor_report(&cfg, None, false, None);
        let r = rescore(&unchecked);
        assert_eq!(r["import_checked"], false);
        assert_eq!(r["unloadable"], serde_json::json!([]));
        assert_ne!(r["status"], "fail", "{r}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A wanted role with an interpreter is one the run uses: DeepLC under the default
    /// `library_irt = auto` runs `deeplc_finetune.py`, so `doctor` checks that it is there.
    #[test]
    fn doctor_checks_the_scripts_of_a_wanted_role_that_resolved() {
        let dir = std::env::temp_dir().join(format!("mumdia_doctor_wanted_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("deeplc_worker.py"), b"").unwrap();
        let mut cfg = Config::default();
        cfg.predict_frag.sidecar_script_dir = dir.display().to_string();
        cfg.predict_frag.deeplc_python = Some("/definitely/not/here/python".into());
        let rep = doctor_report(&cfg, None, false, None);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(rep.scripts.status, "fail");
        assert_eq!(rep.scripts.missing, ["deeplc_finetune.py"]);
        assert!(!rep.ok);
    }

    #[test]
    fn pooled_bands_are_ordered_by_number() {
        let root = std::env::temp_dir().join(format!("mumdia_band_dirs_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for n in ["g00", "g10", "g100", "g11", "g09", "gx", "g", "logs"] {
            std::fs::create_dir_all(root.join(n)).unwrap();
        }
        std::fs::write(root.join("g05"), b"a file, not a band").unwrap();
        let names: Vec<String> = numbered_band_dirs(&root.to_string_lossy())
            .unwrap()
            .iter()
            .map(|(_, p)| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(names, ["g00", "g09", "g10", "g11", "g100"]);
    }

    #[test]
    fn one_acquisition_given_twice_is_refused_however_it_is_spelt() {
        let root = std::env::temp_dir().join(format!("mumdia_dup_inputs_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("sub")).unwrap();
        let a = root.join("a.mzML");
        let b = root.join("b.mzML");
        std::fs::write(&a, b"a").unwrap();
        std::fs::write(&b, b"b").unwrap();
        let s = |p: &std::path::Path| p.to_string_lossy().into_owned();
        assert!(refuse_duplicate_inputs(&[s(&a), s(&b)]).is_ok());
        // The same file through another spelling of its path.
        let again = root.join("sub").join("..").join("a.mzML");
        let e = refuse_duplicate_inputs(&[s(&a), s(&b), s(&again)])
            .unwrap_err()
            .to_string();
        assert!(e.contains("names one file twice"), "{e}");
        // Inputs that do not exist yet are compared as written.
        let missing = s(&root.join("missing.raw"));
        assert!(refuse_duplicate_inputs(&[missing.clone(), s(&a)]).is_ok());
        assert!(refuse_duplicate_inputs(&[missing.clone(), missing]).is_err());
        // And the whole check stops a search before any conversion: a library given by
        // halves, and a file that is not there.
        let cfg = Config::default();
        let inputs = [s(&a), s(&b)];
        let e = refuse_before_conversion(&cfg, &inputs, None, Some("lib_p.parquet"), None)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("requires both --lib-precursors and --lib-fragments"),
            "{e}"
        );
        let e =
            refuse_before_conversion(&cfg, &inputs, Some(&s(&root.join("no.fasta"))), None, None)
                .unwrap_err()
                .to_string();
        assert!(e.contains("--fasta not found"), "{e}");
        let e =
            refuse_before_conversion(&cfg, &[s(&a), s(&root.join("gone.raw"))], None, None, None)
                .unwrap_err()
                .to_string();
        assert!(e.contains("--mzml not found"), "{e}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_moved_experiment_directory_still_finds_the_files_its_manifest_names() {
        let root = std::env::temp_dir().join(format!("mumdia_moved_exp_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        // The experiment was written to `out_hye` and now lives in `<root>/archive/hye`.
        let exp = root.join("archive").join("hye");
        std::fs::create_dir_all(exp.join("r0")).unwrap();
        std::fs::write(exp.join("r0").join("peptide_quant.parquet"), b"x").unwrap();
        std::fs::write(exp.join("scored_combined.parquet"), b"x").unwrap();
        let exp_s = exp.to_string_lossy().into_owned();
        let found = |recorded: &str| std::path::PathBuf::from(in_experiment_dir(&exp_s, recorded));
        assert_eq!(
            found("out_hye/r0/peptide_quant.parquet"),
            exp.join("r0").join("peptide_quant.parquet")
        );
        assert_eq!(
            found("/scratch/job123/out_hye/scored_combined.parquet"),
            exp.join("scored_combined.parquet")
        );
        // A recorded path that still exists is used as it is.
        let still = exp
            .join("scored_combined.parquet")
            .to_string_lossy()
            .into_owned();
        assert_eq!(in_experiment_dir(&exp_s, &still), still);
        // One that is nowhere comes back as recorded, for the reader's error to name.
        assert_eq!(
            in_experiment_dir(&exp_s, "out_hye/r9/peptide_quant.parquet"),
            "out_hye/r9/peptide_quant.parquet"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn pooling_refuses_a_search_with_an_unfinished_band_and_names_it() {
        let root = std::env::temp_dir().join(format!("mumdia_pool_bands_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let groups = root.join("groups");
        let band = |i: u32, files: &[&str]| {
            let d = groups.join(format!("g{i:02}"));
            std::fs::create_dir_all(&d).unwrap();
            for f in files {
                std::fs::write(d.join(f), b"x").unwrap();
            }
        };
        let whole = ["psms_competed.parquet", "chromatograms.parquet"];
        let g = groups.to_string_lossy().into_owned();
        // Three finished bands pool, in band order.
        for i in 0..3 {
            band(i, &whole);
        }
        let bands = complete_bands(&g, false).unwrap();
        assert_eq!(bands.len(), 3);
        assert!(bands[2].competed.contains("g02"));
        // `--psms` also needs the extracted table of every band.
        let e = complete_bands(&g, true).unwrap_err().to_string();
        assert!(
            e.contains("3 of its 3 bands") && e.contains("psms_extracted.parquet"),
            "{e}"
        );
        // A band killed before its competed table, and one that never got a directory (a
        // gap in the numbering): both named, nothing pooled.
        band(4, &["chromatograms.parquet"]);
        let e = complete_bands(&g, false).unwrap_err().to_string();
        assert!(e.contains("2 of its 5 bands"), "{e}");
        assert!(e.contains("g03 (no directory)"), "{e}");
        assert!(e.contains("g04 (no psms_competed.parquet)"), "{e}");
        // The plan knows of bands past the last directory, which the directories cannot.
        std::fs::remove_dir_all(groups.join("g04")).unwrap();
        std::fs::write(
            groups.join("plan.json"),
            r#"{"bands":[{"index":0},{"index":1},{"index":2},{"index":3}]}"#,
        )
        .unwrap();
        let e = complete_bands(&g, false).unwrap_err().to_string();
        assert!(
            e.contains("1 of its 4 bands") && e.contains("g03 (no directory)"),
            "{e}"
        );
        band(3, &whole);
        assert_eq!(complete_bands(&g, false).unwrap().len(), 4);
        // No band at all is an error too, not an empty pool.
        let empty = root.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert!(complete_bands(&empty.to_string_lossy(), false).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }
}
