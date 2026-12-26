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
    let blocked = std::env::temp_dir().join(format!("mumdia_doctor_out_{}", std::process::id()));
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
    let e = refuse_before_conversion(&cfg, &inputs, Some(&s(&root.join("no.fasta"))), None, None)
        .unwrap_err()
        .to_string();
    assert!(e.contains("--fasta not found"), "{e}");
    let e = refuse_before_conversion(&cfg, &[s(&a), s(&root.join("gone.raw"))], None, None, None)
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

#[test]
fn peak_census_cli_accepts_single_file_and_batched_isolation_only() {
    let single = Cli::parse_from(["mumdia", "peak-census", "--mzml", "a.mzML"]);
    match single.cmd {
        Cmd::PeakCensus {
            mzml,
            max_spectra,
            config,
            isolation_only,
        } => {
            assert_eq!(mzml, vec!["a.mzML"]);
            assert_eq!(max_spectra, 0);
            assert!(config.is_none());
            assert!(!isolation_only);
        }
        _ => panic!("expected Cmd::PeakCensus"),
    }

    let batch = Cli::parse_from([
        "mumdia",
        "peak-census",
        "--isolation-only",
        "--max-spectra",
        "10000",
        "--mzml",
        "a.mzML",
        "--mzml",
        "b.mzML",
    ]);
    match batch.cmd {
        Cmd::PeakCensus {
            mzml,
            max_spectra,
            config,
            isolation_only,
        } => {
            assert_eq!(mzml, vec!["a.mzML", "b.mzML"]);
            assert_eq!(max_spectra, 10_000);
            assert!(config.is_none());
            assert!(isolation_only);
        }
        _ => panic!("expected Cmd::PeakCensus"),
    }

    assert!(Cli::try_parse_from(["mumdia", "peak-census", "--isolation-only"]).is_err());
}

#[test]
fn isolation_census_batch_probes_valid_missing_and_corrupt_files_in_order() {
    let root = std::env::temp_dir().join(format!(
        "mumdia_isolation_census_cli_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();

    let valid = root.join("valid.mzML");
    let missing = root.join("missing.mzML");
    let corrupt = root.join("corrupt.mzML");
    let valid_xml = r#"<?xml version="1.0" encoding="utf-8"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">
  <cvList count="1">
    <cv id="MS" fullName="Proteomics Standards Initiative Mass Spectrometry Ontology" version="4.1.0" URI="https://raw.githubusercontent.com/HUPO-PSI/psi-ms-CV/master/psi-ms.obo"/>
  </cvList>
  <fileDescription>
    <fileContent>
      <cvParam cvRef="MS" accession="MS:1000580" name="MSn spectrum"/>
    </fileContent>
  </fileDescription>
  <run id="test">
    <spectrumList count="1">
      <spectrum index="0" id="scan=1" defaultArrayLength="0">
        <cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="2"/>
        <cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum"/>
        <scanList count="1">
          <scan>
            <cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="1.0" unitCvRef="UO" unitAccession="UO:0000031" unitName="minute"/>
          </scan>
        </scanList>
        <precursorList count="1">
          <precursor>
            <isolationWindow>
              <cvParam cvRef="MS" accession="MS:1000827" name="isolation window target m/z" value="500.0"/>
              <cvParam cvRef="MS" accession="MS:1000828" name="isolation window lower offset" value="5.0"/>
              <cvParam cvRef="MS" accession="MS:1000829" name="isolation window upper offset" value="5.0"/>
            </isolationWindow>
          </precursor>
        </precursorList>
        <binaryDataArrayList count="0"/>
      </spectrum>
    </spectrumList>
  </run>
</mzML>
"#;
    std::fs::write(&valid, valid_xml).unwrap();
    std::fs::write(&corrupt, "not xml at all").unwrap();

    let paths = vec![
        valid.to_string_lossy().into_owned(),
        missing.to_string_lossy().into_owned(),
        corrupt.to_string_lossy().into_owned(),
        root.to_string_lossy().into_owned(),
    ];
    let out = isolation_census_batch(&paths, 0);
    assert_eq!(out.len(), 4);
    for (entry, expected_path) in out.iter().zip(&paths) {
        assert_eq!(entry["path"].as_str(), Some(expected_path.as_str()));
    }

    assert!(out[0]["error"].is_null(), "{}", out[0]);
    assert_eq!(out[0]["isolation"]["ms2_spectra"], 1);
    assert_eq!(out[0]["isolation"]["with_offsets"], 1);
    assert_eq!(out[0]["isolation"]["convert_refuses"], false);

    assert!(out[1]["isolation"].is_null());
    assert!(
        out[1]["error"].as_str().unwrap_or("").contains("opening"),
        "{}",
        out[1]
    );

    assert!(out[2]["isolation"].is_null());
    assert!(
        out[2]["error"]
            .as_str()
            .unwrap_or("")
            .contains("contains no MS2 spectra"),
        "{}",
        out[2]
    );

    assert!(out[3]["isolation"].is_null());
    assert!(
        out[3]["error"]
            .as_str()
            .unwrap_or("")
            .contains("not a file"),
        "{}",
        out[3]
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn long_run_table_prefers_verified_local_copy_and_flags_hash_mismatch() {
    let root = std::env::temp_dir().join(format!("mumdia-long-run-table-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let orig = root.join("orig");
    let copy = root.join("copy");
    std::fs::create_dir_all(orig.join("r0")).unwrap();
    std::fs::create_dir_all(copy.join("r0")).unwrap();

    let orig_file = orig.join("r0").join("quant_fragments.parquet");
    let copy_file = copy.join("r0").join("quant_fragments.parquet");
    std::fs::write(&orig_file, b"original-bytes").unwrap();
    std::fs::write(&copy_file, b"original-bytes").unwrap();
    let want_hash = mumdia_io::hash::blake3_file(&orig_file.to_string_lossy()).unwrap();
    let artifact = serde_json::json!({
        "path": orig_file.to_string_lossy(),
        "content_hash": want_hash,
        "schema_version": 2,
    });

    // Simulate the original experiment being regenerated after copying: the original
    // file now has a different hash, while the copy's own `<copy>/r0/quant_fragments.parquet`
    // still matches the copy's manifest hash and must be selected.
    std::fs::write(&orig_file, b"regenerated-orig-bytes").unwrap();
    assert_eq!(
        long_run_table(
            &copy.to_string_lossy(),
            "r0",
            &orig_file.to_string_lossy(),
            &artifact,
            "quant_fragments",
        )
        .unwrap(),
        TableLookup::Found(copy_file.to_string_lossy().into_owned())
    );

    // If the copy's own local file is stale/corrupted, reject it rather than falling back.
    std::fs::write(&copy_file, b"corrupted-copy-bytes").unwrap();
    assert_eq!(
        long_run_table(
            &copy.to_string_lossy(),
            "r0",
            &orig_file.to_string_lossy(),
            &artifact,
            "quant_fragments",
        )
        .unwrap(),
        TableLookup::HashMismatch
    );

    // `long_report_inputs` sets `fragments_unavailable = true` when a recorded table is
    // rejected or missing, and leaves it `false` when no table was recorded at all.
    let artifacts = serde_json::json!({
        "quant_fragments[r0]": artifact,
    });
    let runs = vec!["r0".to_string(), "r1".to_string()];
    let inputs = long_report_inputs(&copy.to_string_lossy(), &artifacts, &runs, &[], true).unwrap();
    assert!(inputs[0].fragments.is_none());
    assert!(inputs[0].fragments_unavailable);
    assert!(inputs[1].fragments.is_none());
    assert!(!inputs[1].fragments_unavailable);

    // If local copy is removed and recorded file is restored, external recorded path works.
    std::fs::remove_file(&copy_file).unwrap();
    std::fs::write(&orig_file, b"original-bytes").unwrap();
    assert_eq!(
        long_run_table(
            &copy.to_string_lossy(),
            "r0",
            &orig_file.to_string_lossy(),
            &artifact,
            "quant_fragments",
        )
        .unwrap(),
        TableLookup::Found(orig_file.to_string_lossy().into_owned())
    );

    // Both removed -> Missing.
    std::fs::remove_file(&orig_file).unwrap();
    assert_eq!(
        long_run_table(
            &copy.to_string_lossy(),
            "r0",
            &orig_file.to_string_lossy(),
            &artifact,
            "quant_fragments",
        )
        .unwrap(),
        TableLookup::Missing
    );

    let _ = std::fs::remove_dir_all(&root);
}
