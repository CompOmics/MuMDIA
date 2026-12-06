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
    let names: Vec<String> = band_dirs(&root.to_string_lossy())
        .unwrap()
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    let _ = std::fs::remove_dir_all(&root);
    assert_eq!(names, ["g00", "g09", "g10", "g11", "g100"]);
}
