//! The generated settings editor, and writing a configuration the engine accepts.
//!
//! # Why the form is generated
//!
//! There are 150 settings. An interface that restated their names, types, defaults
//! and help text would be a second copy of `config.rs`, and the copy that drifts is
//! the one a user reads. So the form is rendered from `configs/config-schema.json`,
//! which `ci/gen_config_reference.py` emits from the same parse that produces the
//! reference document, checked for staleness in CI beside it.
//!
//! # Why only overrides are written
//!
//! `Config` is `deny_unknown_fields` with serde defaults, so a valid configuration
//! contains only what differs from the default. Writing the full 150 keeps nothing
//! useful and freezes every default at the moment the file was saved: a later
//! release that improves a default would not reach anyone who had ever opened this
//! screen. Writing the difference keeps saved configurations short, reviewable, and
//! forward-compatible.
//!
//! # Where a preset comes in
//!
//! The overrides are relative to the engine defaults, and the editor seeds them from
//! the preset selected on the Search screen (`overrides_of`), so what is saved is the
//! preset plus the edits and never silently less than the preset. The Search screen's
//! digest fields take the other route for the built-in library path: `derive` merges
//! them onto the preset file and writes a run configuration, because a person who typed
//! a missed-cleavage count expects it to reach the digest whichever predictor runs.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// One setting, as the schema describes it.
#[derive(Deserialize, Serialize, Clone, Debug)]
pub struct Field {
    pub path: String,
    pub name: String,
    pub section: String,
    pub kind: String,
    pub optional: bool,
    #[serde(default)]
    pub default: serde_json::Value,
    #[serde(default)]
    pub help: String,
    #[serde(default)]
    pub gates: Vec<String>,
    #[serde(default)]
    pub choices: Option<Vec<String>>,
}

#[derive(Deserialize, Serialize, Clone, Debug)]
pub struct Schema {
    pub sections: Vec<String>,
    pub fields: Vec<Field>,
}

/// The settings schema, compiled in.
///
/// Embedded rather than shipped beside the application, for two reasons. It cannot
/// then go missing from a bundle, which is a real failure mode: the first Windows
/// installer built here put `..`-rooted resources in a literal `_up_` directory
/// where nothing would have found them. And it costs nothing in freshness, because
/// the schema is generated from `config.rs` and any change to it requires a rebuild
/// anyway.
///
/// `ci/gen_config_reference.py` writes this file and CI fails when it is stale, so
/// the compiled-in copy is the same one the reference document describes.
const SCHEMA_JSON: &str = include_str!("../../../configs/config-schema.json");

/// Engine settings the application does not offer. `predict_frag.allow_native_predictors`
/// lets the engine build a FASTA library on its native models, which it otherwise refuses;
/// the Search screen blocks such a search instead and has no override.
pub const NOT_OFFERED: &[&str] = &["predict_frag.allow_native_predictors"];

pub fn load_schema() -> Result<Schema, String> {
    let mut schema: Schema = serde_json::from_str(SCHEMA_JSON)
        .map_err(|e| format!("the compiled-in settings schema could not be parsed: {e}"))?;
    schema
        .fields
        .retain(|f| !NOT_OFFERED.contains(&f.path.as_str()));
    Ok(schema)
}

/// Turn `{"extract.gate_min_score": 0.3}` into the nested JSON the engine reads.
///
/// Only the paths present are written, so the result is the override set and
/// nothing else. The keys come from the interface, so two that cannot both hold (`"a"`
/// set to a value and `"a.b"` under it) are an error and never a panic.
pub fn nest(flat: &BTreeMap<String, serde_json::Value>) -> Result<serde_json::Value, String> {
    let mut root = serde_json::Map::new();
    for (path, value) in flat {
        let conflict = || {
            format!(
                "the setting {path} is given both as a value and as a section of values; \
                 it can only be one of them"
            )
        };
        let mut parts: Vec<&str> = path.split('.').collect();
        let Some(last) = parts.pop() else { continue };
        let mut cursor = &mut root;
        for part in parts {
            cursor = cursor
                .entry(part.to_string())
                .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()))
                .as_object_mut()
                .ok_or_else(conflict)?;
        }
        cursor.insert(last.to_string(), value.clone());
    }
    Ok(serde_json::Value::Object(root))
}

/// Where a configuration built in the interface is written.
///
/// Under the per-user data directory rather than beside the results, so the same
/// settings can be reused across searches, and so a results folder stays a results
/// folder.
pub fn config_dir() -> PathBuf {
    crate::components::data_dir().join(CONFIG_DIR_NAME)
}

/// Shared with `components::inventory`, which offers to remove this directory.
pub const CONFIG_DIR_NAME: &str = "configs";

/// The inverse of [`nest`]: a configuration object as `{"extract.gate_min_score": 0.3}`.
///
/// Objects recurse into dotted paths; arrays and scalars are leaves, so a list-valued
/// setting such as `peptidoforms.fixed_mods` stays one entry. An empty object
/// contributes nothing, which is what "no override" means.
pub fn flatten(value: &serde_json::Value) -> BTreeMap<String, serde_json::Value> {
    fn walk(prefix: &str, v: &serde_json::Value, out: &mut BTreeMap<String, serde_json::Value>) {
        match v {
            serde_json::Value::Object(map) => {
                for (k, child) in map {
                    let path = if prefix.is_empty() {
                        k.clone()
                    } else {
                        format!("{prefix}.{k}")
                    };
                    walk(&path, child, out);
                }
            }
            other => {
                if !prefix.is_empty() {
                    out.insert(prefix.to_string(), other.clone());
                }
            }
        }
    }
    let mut out = BTreeMap::new();
    walk("", value, &mut out);
    out
}

/// Deep-merge `over` into `base`: objects merge key by key, everything else (arrays
/// included) is replaced. Replacing arrays is deliberate: the modification lists are
/// the whole list the user asked for, not additions to whatever the preset had.
pub fn merge(base: &mut serde_json::Value, over: &serde_json::Value) {
    match (base, over) {
        (serde_json::Value::Object(b), serde_json::Value::Object(o)) => {
            for (k, v) in o {
                match b.get_mut(k) {
                    Some(slot) if slot.is_object() && v.is_object() => merge(slot, v),
                    _ => {
                        b.insert(k.clone(), v.clone());
                    }
                }
            }
        }
        (b, o) => *b = o.clone(),
    }
}

/// The override set a configuration file amounts to, for seeding the editor.
pub fn overrides_of(path: &str) -> Result<BTreeMap<String, serde_json::Value>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("could not read the preset {path}: {e}"))?;
    let v: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| format!("the preset {path} is not valid JSON: {e}"))?;
    if !v.is_object() {
        return Err(format!("the preset {path} is not a JSON object"));
    }
    Ok(flatten(&v))
}

/// A filename a typed name can safely become, on every platform.
fn safe_name(name: &str) -> String {
    let safe: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if safe.trim_matches('_').is_empty() {
        "settings".to_string()
    } else {
        safe
    }
}

/// Write an override set and hand back the path.
pub fn save(name: &str, flat: BTreeMap<String, serde_json::Value>) -> Result<String, String> {
    derive(name, None, flat)
}

/// `base` (a preset file, or nothing) with `flat` merged on top, as the text of a
/// configuration file.
fn document(
    base: Option<&str>,
    flat: &BTreeMap<String, serde_json::Value>,
) -> Result<String, String> {
    let mut root = match base.filter(|b| !b.trim().is_empty()) {
        Some(b) => {
            let text = std::fs::read_to_string(b)
                .map_err(|e| format!("could not read the preset {b}: {e}"))?;
            let v: serde_json::Value = serde_json::from_str(&text)
                .map_err(|e| format!("the preset {b} is not valid JSON: {e}"))?;
            if !v.is_object() {
                return Err(format!("the preset {b} is not a JSON object"));
            }
            v
        }
        None => serde_json::Value::Object(serde_json::Map::new()),
    };
    merge(&mut root, &nest(flat)?);
    strip_not_offered(&mut root);
    let text = serde_json::to_string_pretty(&root)
        .map_err(|e| format!("could not serialise the settings: {e}"))?;
    Ok(text + "\n")
}

/// Write `text` to a file of its own in the configuration folder: a name no other call
/// uses, so two checks at once never read or remove each other's file.
fn scratch(text: &str) -> Result<PathBuf, String> {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let dir = config_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let path = dir.join(format!(
        ".scratch-{}-{}.json",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::write(&path, text).map_err(|e| format!("could not write {}: {e}", path.display()))?;
    Ok(path)
}

/// Whether `check` (the engine, [`validate`]) accepts `base` with `flat` merged on top,
/// asked of a scratch file that is removed again. Nothing a search reads is touched.
pub fn check_with(
    base: Option<&str>,
    flat: &BTreeMap<String, serde_json::Value>,
    check: &dyn Fn(&str) -> Result<(), String>,
) -> Result<(), String> {
    let tmp = scratch(&document(base, flat)?)?;
    let verdict = check(&tmp.display().to_string());
    let _ = std::fs::remove_file(&tmp);
    verdict
}

/// Write `base` (a preset file, or nothing) with `flat` merged on top as `<name>.json`
/// under `config_dir` and hand back the path, but only once `check` accepts it. This is
/// how the Search screen's digest fields reach the engine on the built-in library path:
/// the run's configuration is the chosen preset plus the fields.
///
/// The text is checked in a scratch file and renamed into place afterwards, so a
/// configuration the engine refuses never replaces the one a search, or a batch that reads
/// it later, was going to use.
pub fn derive_checked(
    name: &str,
    base: Option<&str>,
    flat: BTreeMap<String, serde_json::Value>,
    check: &dyn Fn(&str) -> Result<(), String>,
) -> Result<String, String> {
    let tmp = scratch(&document(base, &flat)?)?;
    let path = config_dir().join(format!("{}.json", safe_name(name)));
    let placed = check(&tmp.display().to_string()).and_then(|()| {
        std::fs::rename(&tmp, &path).map_err(|e| format!("could not write {}: {e}", path.display()))
    });
    if let Err(e) = placed {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(path.display().to_string())
}

/// [`derive_checked`] without a check: the file is written whatever the engine would say.
pub fn derive(
    name: &str,
    base: Option<&str>,
    flat: BTreeMap<String, serde_json::Value>,
) -> Result<String, String> {
    derive_checked(name, base, flat, &|_| Ok(()))
}

/// Remove the settings the application does not offer ([`NOT_OFFERED`]) from a nested
/// configuration, and a section they leave empty, so a configuration the application
/// writes never carries the engine's opt-in for its native models.
fn strip_not_offered(root: &mut serde_json::Value) {
    for path in NOT_OFFERED {
        let Some((section, key)) = path.split_once('.') else {
            continue;
        };
        let Some(obj) = root.as_object_mut() else {
            return;
        };
        let emptied = obj
            .get_mut(section)
            .and_then(|s| s.as_object_mut())
            .is_some_and(|s| {
                s.remove(key);
                s.is_empty()
            });
        if emptied {
            obj.remove(section);
        }
    }
}

const VALIDATE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ValidateKey {
    engine: (PathBuf, Option<std::time::SystemTime>, u64),
    config_sha256: [u8; 32],
}

static VALIDATE_CACHE: std::sync::OnceLock<
    crate::predictors::SingleFlightCache<ValidateKey, Result<(), String>>,
> = std::sync::OnceLock::new();

fn validate_cache() -> &'static crate::predictors::SingleFlightCache<ValidateKey, Result<(), String>>
{
    VALIDATE_CACHE.get_or_init(crate::predictors::SingleFlightCache::new)
}

fn validate_with<F>(
    cache: &crate::predictors::SingleFlightCache<ValidateKey, Result<(), String>>,
    key: ValidateKey,
    run: F,
) -> Result<(), String>
where
    F: FnOnce() -> (Result<(), String>, bool),
{
    cache.get_or_run(
        key,
        Err("configuration check stopped unexpectedly".into()),
        run,
    )
}

/// Ask the engine whether a configuration file is acceptable.
///
/// `doctor` loads the configuration through the same path a run does, so a value the
/// engine would reject is rejected here, while editing, rather than an hour into a
/// search. A missing interpreter is NOT a validation failure: that is what the setup
/// screen and the preflight component check are for, and conflating the two would
/// make every configuration look invalid until the components are installed.
pub fn validate(config_path: &str) -> Result<(), String> {
    use crate::predictors::RunTimeoutError;

    let (exe, _) = crate::engine::resolve()?;
    let bytes =
        std::fs::read(config_path).map_err(|e| format!("could not read {config_path}: {e}"))?;
    let key = ValidateKey {
        engine: crate::predictors::file_sig(&exe),
        config_sha256: crate::predictors::sha256_bytes(&bytes),
    };
    validate_with(validate_cache(), key, || {
        // The same environment every other engine invocation gets. This was the one
        // spawn site that omitted it, which breaks the invariant `stamp_env`'s own doc
        // states: validating a configuration against an engine that cannot see the
        // managed interpreters answers a different question from the one the run will
        // ask, and would report a perfectly good sidecar configuration as unusable.
        let mut cmd = crate::engine::command(&exe);
        crate::components::stamp_env(&mut cmd);
        crate::components::skip_doctor_import_check(&mut cmd);
        cmd.args(["doctor", "--config", config_path, "--json"]);
        let out = match crate::predictors::run_output_within(&mut cmd, VALIDATE_TIMEOUT) {
            Ok(out) => out,
            Err(RunTimeoutError::Spawn(e)) => {
                return (Err(format!("could not run the engine: {e}")), false);
            }
            Err(RunTimeoutError::TimedOut) => {
                return (
                    Err("the engine did not finish checking this configuration within 30 s".into()),
                    false,
                );
            }
        };
        // A configuration the engine cannot even parse produces no JSON at all; that is
        // the case worth reporting, and stderr carries the reason.
        if serde_json::from_slice::<serde_json::Value>(&out.stdout).is_err() {
            let err = String::from_utf8_lossy(&out.stderr);
            let line = err
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty() && !l.contains("INFO") && !l.contains("WARN"))
                .unwrap_or("the engine rejected this configuration");
            let cacheable = out.status.code() == Some(1) && !err.trim().is_empty();
            return (Err(line.trim().to_string()), cacheable);
        }
        (Ok(()), true)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn flat(pairs: &[(&str, serde_json::Value)]) -> BTreeMap<String, serde_json::Value> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    }

    #[test]
    fn nesting_builds_the_shape_the_engine_reads() {
        let v = nest(&flat(&[
            ("extract.gate_min_score", json!(0.3)),
            ("extract.frag_tol_ppm", json!(20.0)),
            ("rescore.classifier", json!("nn_torch")),
            ("threads", json!(8)),
        ]))
        .unwrap();
        assert_eq!(v["extract"]["gate_min_score"], json!(0.3));
        assert_eq!(v["extract"]["frag_tol_ppm"], json!(20.0));
        assert_eq!(v["rescore"]["classifier"], json!("nn_torch"));
        assert_eq!(v["threads"], json!(8));
    }

    #[test]
    fn only_the_given_paths_appear() {
        // The whole point: a saved configuration is the difference from the
        // defaults, so a later release that improves a default still reaches a user
        // who saved settings today.
        let v = nest(&flat(&[("extract.gate_min_score", json!(0.3))])).unwrap();
        let obj = v.as_object().unwrap();
        assert_eq!(obj.len(), 1);
        assert_eq!(obj["extract"].as_object().unwrap().len(), 1);
    }

    #[test]
    fn an_empty_override_set_is_an_empty_object() {
        // Which is a valid configuration meaning "every default", not an error.
        assert_eq!(nest(&BTreeMap::new()).unwrap(), json!({}));
    }

    #[test]
    fn flatten_inverts_nest_and_keeps_lists_whole() {
        let flat = flat(&[
            ("extract.gate_min_score", json!(0.3)),
            ("rescore.classifier", json!("nn_torch")),
            (
                "peptidoforms.fixed_mods",
                json!([{"residue": "C", "name": "Carbamidomethyl"}]),
            ),
            ("threads", json!(8)),
        ]);
        assert_eq!(flatten(&nest(&flat).unwrap()), flat);
        // An empty object is "no override", not a key.
        assert!(flatten(&json!({"extract": {}})).is_empty());
    }

    #[test]
    fn merge_recurses_into_objects_and_replaces_lists() {
        let mut base = json!({
            "predict_frag": {"predictor": "ms2pip", "top_n_fragments": 12},
            "peptidoforms": {"fixed_mods": [{"residue": "C", "name": "Carbamidomethyl"}],
                             "charge_min": 2},
            "rescore": {"classifier": "nn_torch"}
        });
        merge(
            &mut base,
            &nest(&flat(&[
                ("peptidoforms.fixed_mods", json!([])),
                ("peptidoforms.charge_max", json!(3)),
                ("digest.missed_cleavages", json!(1)),
            ]))
            .unwrap(),
        );
        // Untouched preset keys survive; the list is replaced, not appended to.
        assert_eq!(base["predict_frag"]["predictor"], json!("ms2pip"));
        assert_eq!(base["predict_frag"]["top_n_fragments"], json!(12));
        assert_eq!(base["rescore"]["classifier"], json!("nn_torch"));
        assert_eq!(base["peptidoforms"]["fixed_mods"], json!([]));
        assert_eq!(base["peptidoforms"]["charge_min"], json!(2));
        assert_eq!(base["peptidoforms"]["charge_max"], json!(3));
        assert_eq!(base["digest"]["missed_cleavages"], json!(1));
    }

    #[test]
    fn derive_writes_the_preset_plus_the_overrides() {
        // The built-in library path: the Search screen's digest fields on top of the
        // chosen preset, whose own choices (predictor, rescorer) must survive.
        let dir =
            std::env::temp_dir().join(format!("mumdia-console-derive-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let preset = dir.join("preset.json");
        std::fs::write(
            &preset,
            r#"{"predict_frag": {"predictor": "ms2pip", "rt_predictor": "deeplc"},
                "rescore": {"classifier": "nn_torch"},
                "digest": {"missed_cleavages": 2}}"#,
        )
        .unwrap();
        let out = derive(
            "derive-test",
            Some(preset.to_str().unwrap()),
            flat(&[
                ("digest.missed_cleavages", json!(1)),
                ("peptidoforms.variable_mods", json!([])),
            ]),
        )
        .expect("derive should succeed");
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        assert_eq!(v["predict_frag"]["predictor"], json!("ms2pip"));
        assert_eq!(v["rescore"]["classifier"], json!("nn_torch"));
        assert_eq!(v["digest"]["missed_cleavages"], json!(1));
        assert_eq!(v["peptidoforms"]["variable_mods"], json!([]));
        assert_eq!(
            overrides_of(&out).unwrap()["digest.missed_cleavages"],
            json!(1),
            "a derived file reads back as the override set it is"
        );
        let _ = std::fs::remove_file(&out);
        let _ = std::fs::remove_dir_all(&dir);

        // No base: the overrides alone, exactly what `save` always wrote.
        let out = derive("derive-test-nobase", None, flat(&[("threads", json!(4))])).unwrap();
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        assert_eq!(v, json!({"threads": 4}));
        let _ = std::fs::remove_file(&out);
    }

    #[test]
    fn a_written_configuration_never_carries_the_native_opt_in() {
        // From a preset that carries it (the engine's native example does) and from the
        // overrides alone: the application never passes the engine's opt-in.
        let dir = std::env::temp_dir().join(format!(
            "mumdia-console-derive-optin-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let preset = dir.join("preset.json");
        std::fs::write(
            &preset,
            r#"{"predict_frag": {"allow_native_predictors": true, "predictor": "ms2pip"},
                "features": {"set": "extended"}}"#,
        )
        .unwrap();
        let out = derive(
            "derive-test-optin",
            Some(preset.to_str().unwrap()),
            flat(&[]),
        )
        .unwrap();
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        assert_eq!(
            v,
            json!({"predict_frag": {"predictor": "ms2pip"}, "features": {"set": "extended"}})
        );
        let _ = std::fs::remove_file(&out);

        let out = derive(
            "derive-test-optin-flat",
            None,
            flat(&[("predict_frag.allow_native_predictors", json!(true))]),
        )
        .unwrap();
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        assert_eq!(v, json!({}), "an emptied section is removed");
        let _ = std::fs::remove_file(&out);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn conflicting_dotted_keys_are_an_error_not_a_panic() {
        // `"a"` as a value and `"a.b"` under it cannot both hold, at any depth. The keys
        // come from the interface; this used to be an `expect` in the backend process.
        for pairs in [
            vec![("a", json!(1)), ("a.b", json!(2))],
            vec![("a", json!(null)), ("a.b", json!(2))],
            vec![("a", json!([1, 2])), ("a.b.c", json!(2))],
            vec![("a.b", json!("leaf")), ("a.b.c", json!(2))],
        ] {
            let err = nest(&flat(&pairs)).unwrap_err();
            assert!(err.contains("section"), "{pairs:?}: {err}");
            assert!(derive("derive-test-conflict", None, flat(&pairs)).is_err());
            assert!(check_with(None, &flat(&pairs), &|_| Ok(())).is_err());
        }
        // A section given whole and one of its members given dotted is not a conflict:
        // the member is set in the section, as before.
        assert_eq!(
            nest(&flat(&[("a", json!({"b": 1, "c": 3})), ("a.b", json!(2))])).unwrap(),
            json!({"a": {"b": 2, "c": 3}})
        );
        // Odd keys nest without a panic too.
        assert_eq!(
            nest(&flat(&[("", json!(1)), ("a..b", json!(2))])).unwrap(),
            json!({"": 1, "a": {"": {"b": 2}}})
        );
    }

    #[test]
    fn a_refused_configuration_never_replaces_the_one_in_use() {
        let good = derive("derive-test-checked", None, flat(&[("threads", json!(4))])).unwrap();
        let before = std::fs::read_to_string(&good).unwrap();
        // The check reads the new text in a file of its own, and its refusal leaves the
        // saved file as it was and no scratch file behind.
        let seen = std::sync::Mutex::new(String::new());
        let err = derive_checked(
            "derive-test-checked",
            None,
            flat(&[("threads", json!(-1))]),
            &|p| {
                assert_ne!(p, good);
                *seen.lock().unwrap() = p.to_string();
                assert!(std::fs::read_to_string(p).unwrap().contains("-1"));
                Err("refused".into())
            },
        )
        .unwrap_err();
        assert_eq!(err, "refused");
        assert_eq!(std::fs::read_to_string(&good).unwrap(), before);
        let scratch = seen.lock().unwrap().clone();
        assert!(!scratch.is_empty() && !std::path::Path::new(&scratch).exists());
        // Accepted: the new text is the file, under the same name.
        let again = derive_checked(
            "derive-test-checked",
            None,
            flat(&[("threads", json!(8))]),
            &|_| Ok(()),
        )
        .unwrap();
        assert_eq!(again, good);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(&good).unwrap())
                .unwrap(),
            json!({"threads": 8})
        );
        let _ = std::fs::remove_file(&good);
    }

    #[test]
    fn two_checks_at_once_use_files_of_their_own() {
        let names = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    check_with(None, &flat(&[("threads", json!(2))]), &|p| {
                        names.lock().unwrap().push(p.to_string());
                        std::thread::sleep(std::time::Duration::from_millis(30));
                        assert!(
                            std::path::Path::new(p).is_file(),
                            "{p} was removed under its check"
                        );
                        Ok(())
                    })
                    .unwrap();
                });
            }
        });
        let mut names = names.into_inner().unwrap();
        assert!(names.iter().all(|p| !std::path::Path::new(p).exists()));
        names.sort();
        names.dedup();
        assert_eq!(names.len(), 4, "{names:?}");
    }

    #[test]
    fn a_hostile_name_cannot_escape_the_configuration_directory() {
        let dir = config_dir();
        for name in ["../../evil", "a/b", "c:\\d", "..", ""] {
            let p = save(name, BTreeMap::new()).expect("save should succeed");
            let p = PathBuf::from(p);
            assert_eq!(
                p.parent().map(|x| x.to_path_buf()),
                Some(dir.clone()),
                "{name:?} escaped to {}",
                p.display()
            );
            let _ = std::fs::remove_file(&p);
        }
    }

    /// The schema ships with the repository, so this runs everywhere the tests do.
    #[test]
    fn the_shipped_schema_parses_and_describes_real_settings() {
        let Ok(s) = load_schema() else {
            eprintln!("config-schema.json not found from this build; skipping");
            return;
        };
        assert!(
            s.fields.len() > 100,
            "expected the full settings set, got {}",
            s.fields.len()
        );
        // The engine's opt-in for the native models is not offered (`NOT_OFFERED`), although
        // the schema the reference is generated from describes it.
        assert!(SCHEMA_JSON.contains("\"predict_frag.allow_native_predictors\""));
        assert!(s
            .fields
            .iter()
            .all(|f| !NOT_OFFERED.contains(&f.path.as_str())));
        let gate = s
            .fields
            .iter()
            .find(|f| f.path == "extract.gate_min_score")
            .expect("a known setting should be present");
        assert_eq!(gate.kind, "float");
        assert_eq!(gate.default, json!(0.6));
        assert!(
            !gate.help.is_empty(),
            "help text should come from the doc comment"
        );

        let group_by = s
            .fields
            .iter()
            .find(|f| f.path == "compete.group_by")
            .expect("an enum setting should be present");
        assert_eq!(group_by.kind, "enum");
        let choices = group_by.choices.as_ref().expect("an enum has choices");
        assert!(choices.contains(&"base_peptide".to_string()), "{choices:?}");

        // Gate markers are what stop a benchmark-gated parameter being changed as if
        // it were ordinary.
        assert!(
            s.fields.iter().any(|f| !f.gates.is_empty()),
            "some settings are documented as gated and should be marked"
        );
    }

    #[test]
    fn validate_cache_hits_across_different_scratch_paths_with_same_content() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cache = crate::predictors::SingleFlightCache::<ValidateKey, Result<(), String>>::new();
        let calls = AtomicUsize::new(0);
        let bytes = br#"{"threads": 4}"#;
        let engine = (PathBuf::from("mumdia"), None, 100);
        let k1 = ValidateKey {
            engine: engine.clone(),
            config_sha256: crate::predictors::sha256_bytes(bytes),
        };
        let k2 = ValidateKey {
            engine,
            config_sha256: crate::predictors::sha256_bytes(bytes),
        };
        assert!(validate_with(&cache, k1, || {
            calls.fetch_add(1, Ordering::SeqCst);
            (Ok(()), true)
        })
        .is_ok());
        assert!(validate_with(&cache, k2, || {
            calls.fetch_add(1, Ordering::SeqCst);
            (Err("should hit cache".into()), true)
        })
        .is_ok());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn validate_does_not_cache_timeout_or_spawn_errors() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cache = crate::predictors::SingleFlightCache::<ValidateKey, Result<(), String>>::new();
        let calls = AtomicUsize::new(0);
        let key = ValidateKey {
            engine: (PathBuf::from("mumdia"), None, 100),
            config_sha256: crate::predictors::sha256_bytes(br#"{"threads": 8}"#),
        };
        assert!(validate_with(&cache, key.clone(), || {
            calls.fetch_add(1, Ordering::SeqCst);
            (Err("timed out".into()), false)
        })
        .is_err());
        assert!(validate_with(&cache, key, || {
            calls.fetch_add(1, Ordering::SeqCst);
            (Ok(()), true)
        })
        .is_ok());
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }
}
