//! Run manifest (docs/03_io_layer.md): per-artifact provenance for a chained
//! run. The current orchestrator records but does not consume the manifest: it
//! does not cache, resume, or skip unchanged stages. Standalone stages remain
//! reusable because their inputs are path-addressable.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArtifactRecord {
    pub logical_name: String,
    pub path: String,
    pub format: String,
    pub schema_name: String,
    pub schema_version: u32,
    pub rows: u64,
    pub content_hash: String,
    pub producing_stage: String,
    pub config_hash: String,
}

/// One run input, hashed so a result can be tied back to the exact bytes it came
/// from. The engine's own artifacts were always recorded this way; its inputs were
/// not, so a manifest could not answer "which mzML produced this?".
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InputRecord {
    pub path: String,
    pub bytes: u64,
    pub content_hash: String,
}

/// A run whose retention-time calibration was not fitted: its seed left fewer target
/// anchors than `rt_im_train.min_seed_for_calibration`, so the RT windows are unbounded
/// (`insufficient_anchors_unbounded`) or the broad fixed fallback (`fallback_fixed`).
/// Recorded by `mumdia::stages::rt_health` only when it happens, so the manifest of every
/// calibrated run keeps its bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RtCalibrationGap {
    /// The run's name: the input file stem of a single run, the run directory of an
    /// experiment.
    pub run: String,
    /// `run` for a single search; `first_pass` or `second_pass` in an experiment.
    pub pass: String,
    /// `calibration_status` from the run's `cal.json`.
    pub calibration_status: String,
    /// The target anchors the fit had (`n_train` in `cal.json`).
    pub n_train: u64,
    /// The `cal.json` the status was read from.
    pub cal_json: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Manifest {
    pub mumdia_version: String,
    /// Source identity of the binary: the short commit it was built from, with a
    /// `-dirty` suffix when the worktree carried uncommitted changes, and that
    /// commit's date. `unknown` when the build had no git available. Stamped by
    /// this crate's `build.rs`.
    #[serde(default)]
    pub git_sha: String,
    #[serde(default)]
    pub commit_date: String,
    /// The command line, so a run can be repeated without reconstructing it from
    /// memory. Flags that are not in the config (`--top-peaks-ms2`, `--threads`,
    /// `--max-spectra`) live only here.
    #[serde(default)]
    pub cli_args: Vec<String>,
    /// Resolved config JSON (fully expanded), and its hash.
    pub config_json: String,
    pub config_hash: String,
    /// Sidecar / predictor model identities recorded per stage.
    pub model_identities: BTreeMap<String, String>,
    /// Hashed run inputs, keyed by role (`mzml`, `fasta`, `lib_precursors`, ...).
    #[serde(default)]
    pub inputs: BTreeMap<String, InputRecord>,
    pub artifacts: BTreeMap<String, ArtifactRecord>,
    /// Runs without a retention-time calibration ([`RtCalibrationGap`]). Written only
    /// when non-empty, so a calibrated run's manifest is byte-identical to one written
    /// before the field existed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rt_calibration_missing: Vec<RtCalibrationGap>,
    /// What `output.retain` removed from the output directory after the run
    /// ([`Retention`]). Written only below `all` (the default tier is `evidence`, so a
    /// default manifest carries it), so a manifest of `all` keeps the bytes it had before
    /// the field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retention: Option<Retention>,
    /// Why the reports carry no protein annotations ([`ProteinAnnotationsGap`]). Written only
    /// for a library search without any, so every other manifest keeps its bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protein_annotations_missing: Option<ProteinAnnotationsGap>,
    /// What `convert.tdf_min_points = "auto"` chose and on what: the decision, the measure,
    /// the threshold and every diaPASEF run's MS2 load. Written only under `"auto"`, so every
    /// other manifest keeps its bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tdf_min_points_auto: Option<serde_json::Value>,
}

/// A search from a library whose reports carry no protein annotations: the library has no
/// `protein_ids`, `protein_names` and `genes` columns, no `protein_annotations.parquet` sits
/// beside it and none was given (`mumdia::protein_annotations`). Recorded only then, so the
/// manifest of every annotated search keeps its bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProteinAnnotationsGap {
    /// The library precursor table the search was given.
    pub lib_precursors: String,
    /// The warning the search logged, which says what is empty and how to fill it.
    pub warning: String,
}

/// The record of a retention tier applied to a finished output directory
/// (`output.retain`, `mumdia::retain`; `scripts/prune_outputs.py` writes the same fields to
/// `pruned.json`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Retention {
    /// `viewer`, `evidence` or `results`.
    pub tier: String,
    /// Whether the second pass applied, so the first-pass per-run tables were not evidence.
    pub second_pass: bool,
    /// Every file removed, relative to the output directory, in path order.
    pub removed: Vec<RemovedFile>,
    /// The sizes of the removed files, summed.
    pub bytes_removed: u64,
    /// The bytes released: a file hard-linked elsewhere in the directory counts once, when
    /// its last link is removed. Includes what thinning a table released.
    pub bytes_freed: u64,
    /// The peak tables `evidence` thinned in place rather than removed. Absent under every
    /// other tier, so their manifests keep their bytes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub thinned: Vec<ThinnedFile>,
}

/// A `spectra_ms2.parquet` the `evidence` tier thinned in place: every row kept, the peak
/// lists kept only for the apex scans of the run's scored rows at `run_psm_q` of 5% or better
/// (`mumdia::retain::thin`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThinnedFile {
    /// Relative to the output directory, `/`-separated.
    pub path: String,
    pub bytes_before: u64,
    pub bytes_after: u64,
    /// The rows of the table.
    pub scans: u64,
    /// The rows that kept their peak lists.
    pub scans_kept: u64,
    /// The content hash the manifest recorded for the full table, when it recorded one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_hash: Option<String>,
}

/// One file a retention tier removed.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemovedFile {
    /// Relative to the output directory, `/`-separated.
    pub path: String,
    /// `results`, `viewer`, `spectra`, `intermediate` or `scratch`: the class that decided it.
    pub class: String,
    pub bytes: u64,
    /// The content hash the manifest recorded for the file, when it recorded one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_hash: Option<String>,
}

impl Manifest {
    pub fn new(config_json: String, config_hash: String) -> Self {
        Self {
            mumdia_version: env!("CARGO_PKG_VERSION").to_string(),
            git_sha: env!("MUMDIA_GIT_SHA").to_string(),
            commit_date: env!("MUMDIA_COMMIT_DATE").to_string(),
            // Read here rather than threaded down from `main`: a manifest is only
            // ever built inside a CLI invocation, and every call site would
            // otherwise have to carry the same value unchanged.
            cli_args: std::env::args().collect(),
            config_json,
            config_hash,
            model_identities: BTreeMap::new(),
            inputs: BTreeMap::new(),
            artifacts: BTreeMap::new(),
            rt_calibration_missing: Vec::new(),
            retention: None,
            protein_annotations_missing: None,
            tdf_min_points_auto: None,
        }
    }

    /// Record a hashed input. `role` is the logical slot, not the flag name, so a
    /// reader does not need to know which CLI spelling was used.
    pub fn record_input(&mut self, role: &str, path: &str, bytes: u64, content_hash: String) {
        self.inputs.insert(
            role.to_string(),
            InputRecord {
                path: path.to_string(),
                bytes,
                content_hash,
            },
        );
    }

    /// The one-line provenance stamp a benchmark record should quote.
    pub fn provenance(&self) -> String {
        format!(
            "mumdia {} ({}, {})",
            self.mumdia_version, self.git_sha, self.commit_date
        )
    }

    pub fn record(&mut self, r: ArtifactRecord) {
        self.artifacts.insert(r.logical_name.clone(), r);
    }

    pub fn get(&self, logical_name: &str) -> Option<&ArtifactRecord> {
        self.artifacts.get(logical_name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(name: &str) -> ArtifactRecord {
        ArtifactRecord {
            logical_name: name.to_string(),
            path: format!("out/{name}.parquet"),
            format: "parquet".into(),
            schema_name: name.to_string(),
            schema_version: 1,
            rows: 7,
            content_hash: "a".repeat(64),
            producing_stage: "test".into(),
            config_hash: "b".repeat(64),
        }
    }

    #[test]
    fn new_stamps_the_build_identity() {
        let m = Manifest::new("{}".into(), "c".repeat(64));
        assert_eq!(m.mumdia_version, env!("CARGO_PKG_VERSION"));
        // build.rs always sets these, falling back to "unknown" without git, so an
        // empty value means the stamp was lost rather than unavailable.
        assert!(!m.git_sha.is_empty(), "git_sha not stamped");
        assert!(!m.commit_date.is_empty(), "commit_date not stamped");
        // Under `cargo test` the arguments are the harness's, which is fine: the
        // assertion is that something was captured, not what.
        assert!(!m.cli_args.is_empty(), "cli_args not captured");
        assert!(m.provenance().contains(&m.git_sha));
        assert!(m.provenance().starts_with("mumdia "));
    }

    #[test]
    fn inputs_and_artifacts_are_keyed_and_ordered() {
        let mut m = Manifest::new("{}".into(), "c".repeat(64));
        m.record_input("mzml", "run.mzML", 1234, "d".repeat(64));
        m.record_input("fasta", "proteome.fasta", 99, "e".repeat(64));
        m.record(record("features"));
        m.record(record("chromatograms"));

        assert_eq!(m.inputs["mzml"].bytes, 1234);
        assert_eq!(m.inputs["fasta"].path, "proteome.fasta");
        assert_eq!(m.get("features").unwrap().rows, 7);
        // BTreeMap, so the JSON key order is fixed rather than hash-dependent.
        // Determinism of the manifest matters: it is hashed and diffed.
        let keys: Vec<&str> = m.artifacts.keys().map(String::as_str).collect();
        assert_eq!(keys, vec!["chromatograms", "features"]);
        let ikeys: Vec<&str> = m.inputs.keys().map(String::as_str).collect();
        assert_eq!(ikeys, vec!["fasta", "mzml"]);
    }

    #[test]
    fn an_older_manifest_without_the_provenance_fields_still_parses() {
        // Manifests already exist on disk from before these fields were added.
        // They must keep loading, which is what `#[serde(default)]` buys; without
        // it every prior run's manifest would become unreadable.
        let old = r#"{
            "mumdia_version": "0.1.0",
            "config_json": "{}",
            "config_hash": "abc",
            "model_identities": {"rescorer": "native-percolator-lite-v1"},
            "artifacts": {}
        }"#;
        let m: Manifest = serde_json::from_str(old).expect("older manifest must parse");
        assert_eq!(m.mumdia_version, "0.1.0");
        assert!(m.git_sha.is_empty());
        assert!(m.cli_args.is_empty());
        assert!(m.inputs.is_empty());
        assert_eq!(m.model_identities["rescorer"], "native-percolator-lite-v1");
    }

    /// The calibration-gap field is written only when a run had one, so the manifest of a
    /// calibrated run has exactly the keys it had before the field existed.
    #[test]
    fn the_calibration_gap_field_is_written_only_when_present() {
        let mut m = Manifest::new("{}".into(), "c".repeat(64));
        let json = serde_json::to_string(&m).unwrap();
        assert!(!json.contains("rt_calibration_missing"), "{json}");
        m.rt_calibration_missing.push(RtCalibrationGap {
            run: "r1".into(),
            pass: "run".into(),
            calibration_status: "insufficient_anchors_unbounded".into(),
            n_train: 0,
            cal_json: "out/cal.json".into(),
        });
        let json = serde_json::to_string(&m).unwrap();
        assert!(
            json.contains("\"rt_calibration_missing\":[{\"run\":\"r1\""),
            "{json}"
        );
        let back: Manifest = serde_json::from_str(&json).unwrap();
        assert_eq!(back.rt_calibration_missing, m.rt_calibration_missing);
    }

    /// The protein-annotation gap is written only for a library search without annotations,
    /// so the manifest of a FASTA search, or of an annotated library search, has exactly the
    /// keys it had before the field existed.
    #[test]
    fn the_protein_annotation_gap_is_written_only_when_present() {
        let mut m = Manifest::new("{}".into(), "c".repeat(64));
        let json = serde_json::to_string(&m).unwrap();
        assert!(!json.contains("protein_annotations_missing"), "{json}");
        m.protein_annotations_missing = Some(ProteinAnnotationsGap {
            lib_precursors: "lib/lib_precursors.parquet".into(),
            warning: "no protein annotations".into(),
        });
        let json = serde_json::to_string(&m).unwrap();
        assert!(
            json.contains(
                "\"protein_annotations_missing\":{\"lib_precursors\":\"lib/lib_precursors.parquet\""
            ),
            "{json}"
        );
        let back: Manifest = serde_json::from_str(&json).unwrap();
        assert_eq!(
            back.protein_annotations_missing,
            m.protein_annotations_missing
        );
    }

    /// A retention block without a thinned table is the block it was before `thinned`
    /// existed, so the manifests of `viewer` and `results` keep their bytes; with one, it
    /// round-trips.
    #[test]
    fn thinned_is_written_only_when_a_table_was_thinned() {
        let mut r = Retention {
            tier: "viewer".into(),
            ..Default::default()
        };
        assert_eq!(
            serde_json::to_string(&r).unwrap(),
            r#"{"tier":"viewer","second_pass":false,"removed":[],"bytes_removed":0,"bytes_freed":0}"#
        );
        r.thinned.push(ThinnedFile {
            path: "a/spectra/spectra_ms2.parquet".into(),
            bytes_before: 9,
            bytes_after: 3,
            scans: 4,
            scans_kept: 2,
            content_hash: None,
        });
        let json = serde_json::to_string(&r).unwrap();
        assert!(
            json.ends_with(
                r#""thinned":[{"path":"a/spectra/spectra_ms2.parquet","bytes_before":9,"bytes_after":3,"scans":4,"scans_kept":2}]}"#
            ),
            "{json}"
        );
        assert_eq!(serde_json::from_str::<Retention>(&json).unwrap(), r);
    }

    #[test]
    fn round_trips_through_json() {
        let mut m = Manifest::new("{\"a\":1}".into(), "c".repeat(64));
        m.record_input("mzml", "run.mzML", 5, "f".repeat(64));
        m.record(record("features"));
        m.model_identities
            .insert("rescorer".into(), "native-percolator-lite-v1".into());
        let json = serde_json::to_string(&m).unwrap();
        let back: Manifest = serde_json::from_str(&json).unwrap();
        assert_eq!(back.config_hash, m.config_hash);
        assert_eq!(
            back.inputs["mzml"].content_hash,
            m.inputs["mzml"].content_hash
        );
        assert_eq!(back.artifacts["features"].rows, 7);
        assert_eq!(back.git_sha, m.git_sha);
    }
}
