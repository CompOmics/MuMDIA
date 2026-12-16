//! MuMDIA pipeline library: stage implementations and shared machinery.
//! The `mumdia` binary is a thin CLI over these modules; exposing them as a lib
//! lets integration tests drive stages directly (docs/01_overview_and_dataflow.md).

pub mod cache;
pub mod calibrate;
pub mod chromatograms;
pub mod colread;
pub mod fdr;
pub mod groups;
pub mod index;
pub mod instrument;
pub mod library_cache;
pub mod masscal;
pub mod matchers;
pub mod memlog;
pub mod offsets;
pub mod peaks;
pub mod pout2prot;
pub mod predict;
pub mod prestage;
pub mod protein_annotations;
pub mod python;
pub mod quant_lfq;
pub mod raw;
pub mod rescoring;
pub mod retain;
pub mod sample_sheet;
pub mod sched;
pub mod sidecar;
pub mod solve;
pub mod spectra;
pub mod stages;
pub mod stats;
pub mod storage;
pub mod ztscan;
