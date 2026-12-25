//! SCIEX ZT Scan DIA files in the console: recognised before a search starts, and the
//! ZT Scan analysis.
//!
//! A ZT Scan DIA mzML written by the SCIEX MS Data Converter names each MS2 spectrum's
//! quadrupole position (the isolation window target) and not the window the quadrupole
//! isolated. The engine recognises such a file by its isolation census (the `isolation` block
//! of `mumdia peak-census`), reads it with the half-width the census suggests and searches it
//! with the ZT Scan analysis by itself (docs/37_ztscan.md, "Automatic for ZT Scan files"). The
//! console asks the same census before a search starts, rather than keeping a copy of the
//! rule here, so it can say what it found, show the half-width the engine will use, and set
//! the library's search space for a library it builds from a FASTA.
//!
//! The analysis needs nothing from the console. Only turning it off does: [`off_overrides`]
//! sets every key the engine would turn on to its off value, explicitly. The keys are those
//! the recipe (`configs/examples/ztscan.json`) sets on top of the imported-library recipe,
//! which the engine's tests hold equal to the keys it turns on.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// The ZT Scan recipe, compiled in like the other presets (see `main.rs`).
pub const RECIPE: &str = include_str!("../../../configs/examples/ztscan.json");

/// The imported-library recipe the ZT Scan recipe extends.
pub const LIBRARY_RECIPE: &str = include_str!("../../../configs/examples/diann-library.json");

/// Files probed at once by [`probe_all_with`] (and the legacy-engine fallback when an older
/// `mumdia` binary predates `--isolation-only`). Each legacy probe is an engine process that
/// reads the mzML's index (about 0.7 GB for a 42 GB ZT Scan run) and its first
/// [`PROBE_SPECTRA`] spectra (about 2 s).
const PROBES_AT_ONCE: usize = 4;

/// Spectra the probe reads from the head of each file: the sample `convert` decides its
/// refusal on (10,000 spectra, 15 cycles of the 663-step K562 method), so a method with more
/// steps a cycle is still seen to repeat.
pub const PROBE_SPECTRA: usize = 10_000;

/// What the engine's isolation census says about one selected file.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct Probe {
    pub path: String,
    /// The `isolation` block of `mumdia peak-census` (`convert_refuses`,
    /// `scanning_quadrupole`, `suggested_half_width`, `layout`, ...); `None` for a file that
    /// was not probed (not an mzML) or could not be read.
    #[serde(default)]
    pub isolation: Option<serde_json::Value>,
    /// Why the engine could not read the file, when it could not.
    #[serde(default)]
    pub error: Option<String>,
}

/// Whether a path is an mzML, the only input probed: a vendor file would be converted by the
/// census first, which takes minutes and writes beside the input.
pub fn is_mzml(path: &str) -> bool {
    std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("mzml"))
}

/// Probe one file with `census` (the engine's peak census of its first `PROBE_SPECTRA` spectra).
fn probe_with(
    path: &str,
    census: &(dyn Fn(&str) -> Result<serde_json::Value, String> + Sync),
) -> Probe {
    if !is_mzml(path) {
        return Probe {
            path: path.to_string(),
            ..Probe::default()
        };
    }
    match census(path) {
        Ok(v) => Probe {
            path: path.to_string(),
            isolation: v.get("isolation").cloned(),
            error: None,
        },
        Err(e) => Probe {
            path: path.to_string(),
            isolation: None,
            error: Some(e),
        },
    }
}

/// Probe every path with `census`, `PROBES_AT_ONCE` at a time, in the order given.
pub fn probe_all_with(
    paths: &[String],
    census: &(dyn Fn(&str) -> Result<serde_json::Value, String> + Sync),
) -> Vec<Probe> {
    let mut out = Vec::with_capacity(paths.len());
    for chunk in paths.chunks(PROBES_AT_ONCE) {
        let got: Vec<Probe> = std::thread::scope(|s| {
            let handles: Vec<_> = chunk
                .iter()
                .map(|p| s.spawn(move || probe_with(p, census)))
                .collect();
            handles
                .into_iter()
                .zip(chunk)
                .map(|(h, p)| {
                    h.join().unwrap_or_else(|_| Probe {
                        path: p.clone(),
                        isolation: None,
                        error: Some("the probe of this file failed".into()),
                    })
                })
                .collect()
        });
        out.extend(got);
    }
    out
}

/// Conservative character budget for one `mumdia peak-census --isolation-only` command line,
/// leaving headroom below Windows' 32,767-character `CreateProcessW` limit. Any normal
/// experiment fits in a single engine invocation.
const MAX_BATCH_CMD_CHARS: usize = 24_000;

/// Split `indices` (into `paths`) into chunks whose combined `--mzml <path>` arguments stay
/// within `budget` characters, always placing at least one index in each chunk.
fn batch_chunks<'a>(indices: &'a [usize], paths: &[String], budget: usize) -> Vec<&'a [usize]> {
    let mut chunks = Vec::new();
    let mut start = 0;
    let mut used = 0usize;
    for (pos, &idx) in indices.iter().enumerate() {
        // Account for ` --mzml "<path>"` (flag, spaces, quotes, and path length).
        let cost = paths[idx].len().saturating_add(12);
        if pos > start && used.saturating_add(cost) > budget {
            chunks.push(&indices[start..pos]);
            start = pos;
            used = cost;
        } else {
            used = used.saturating_add(cost);
        }
    }
    if start < indices.len() {
        chunks.push(&indices[start..]);
    }
    chunks
}

type BatchProbeFn<'a> = &'a dyn Fn(&[&str]) -> Result<Vec<Probe>, String>;

/// Probe every mzML in `paths` by calling `batch` on each command-line-sized chunk of mzML
/// paths, leaving non-mzML entries unprobed and preserving `paths` order.
fn probe_all_batch_with(paths: &[String], budget: usize, batch: BatchProbeFn<'_>) -> Vec<Probe> {
    let mut out: Vec<Probe> = paths
        .iter()
        .map(|p| Probe {
            path: p.clone(),
            ..Probe::default()
        })
        .collect();
    let mzml_indices: Vec<usize> = paths
        .iter()
        .enumerate()
        .filter(|(_, p)| is_mzml(p))
        .map(|(i, _)| i)
        .collect();
    if mzml_indices.is_empty() {
        return out;
    }
    for chunk in batch_chunks(&mzml_indices, paths, budget) {
        let chunk_paths: Vec<&str> = chunk.iter().map(|&i| paths[i].as_str()).collect();
        match batch(&chunk_paths) {
            Ok(results) if results.len() == chunk.len() => {
                for (&idx, mut res) in chunk.iter().zip(results) {
                    res.path = paths[idx].clone();
                    out[idx] = res;
                }
            }
            Ok(results) => {
                let mut by_path: std::collections::HashMap<String, Probe> =
                    results.into_iter().map(|r| (r.path.clone(), r)).collect();
                for &idx in chunk {
                    if let Some(mut res) = by_path.remove(&paths[idx]) {
                        res.path = paths[idx].clone();
                        out[idx] = res;
                    } else {
                        out[idx].error =
                            Some("the engine returned an incomplete isolation census".into());
                    }
                }
            }
            Err(e) => {
                for &idx in chunk {
                    out[idx].error = Some(e.clone());
                }
            }
        }
    }
    out
}

/// Fallback per-file `peak-census` for an older engine binary that predates
/// `--isolation-only`, without `components::stamp_env` (mzML inputs need no managed Python
/// environment or vendor converter).
fn peak_census_no_env(
    exe: &std::path::Path,
    mzml: &str,
    max_spectra: usize,
) -> Result<serde_json::Value, String> {
    let out = crate::engine::command(exe)
        .args(["peak-census", "--mzml", mzml, "--max-spectra"])
        .arg(max_spectra.to_string())
        .output()
        .map_err(|e| format!("could not run the engine: {e}"))?;
    serde_json::from_slice(&out.stdout).map_err(|_| {
        String::from_utf8_lossy(&out.stderr)
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("the engine could not read this mzML")
            .trim()
            .to_string()
    })
}

/// Run one batched `mumdia peak-census --isolation-only` invocation without
/// `components::stamp_env`: the head-only isolation census reads mzML files directly and
/// touches no Python environment, vendor converter, cache, or temporary folder.
fn probe_batch_engine(exe: &std::path::Path, mzmls: &[&str]) -> Result<Vec<Probe>, String> {
    let mut cmd = crate::engine::command(exe);
    cmd.args([
        "peak-census",
        "--isolation-only",
        "--max-spectra",
        &PROBE_SPECTRA.to_string(),
    ]);
    for p in mzmls {
        cmd.arg("--mzml").arg(p);
    }
    let out = cmd
        .output()
        .map_err(|e| format!("could not run the engine: {e}"))?;
    if out.status.success() {
        return serde_json::from_slice::<Vec<Probe>>(&out.stdout)
            .map_err(|e| format!("could not parse engine isolation census: {e}"));
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    if stderr.contains("--isolation-only") && stderr.contains("unexpected argument") {
        let owned: Vec<String> = mzmls.iter().map(|s| (*s).to_string()).collect();
        return Ok(probe_all_with(&owned, &|p: &str| {
            peak_census_no_env(exe, p, PROBE_SPECTRA)
        }));
    }
    Err(stderr
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("the engine could not read these mzML files")
        .trim()
        .to_string())
}

/// Probe every selected mzML through the engine in a single batched `--isolation-only`
/// invocation (chunked only if the command line would approach Windows' length limit),
/// without stamping the Python/converter environment.
pub fn probe_all(paths: &[String]) -> Vec<Probe> {
    if !paths.iter().any(|p| is_mzml(p)) {
        return paths
            .iter()
            .map(|p| Probe {
                path: p.clone(),
                ..Probe::default()
            })
            .collect();
    }
    let (exe, _) = match crate::engine::resolve() {
        Ok(resolved) => resolved,
        Err(e) => {
            return paths
                .iter()
                .map(|p| Probe {
                    path: p.clone(),
                    isolation: None,
                    error: is_mzml(p).then(|| e.clone()),
                })
                .collect();
        }
    };
    probe_all_batch_with(paths, MAX_BATCH_CMD_CHARS, &|chunk| {
        probe_batch_engine(&exe, chunk)
    })
}

/// The ZT Scan recipe as overrides: every setting of [`RECIPE`] that [`LIBRARY_RECIPE`] does
/// not set to the same value: the half-width and the keys of the ZT Scan analysis.
pub fn recipe_overrides() -> Result<BTreeMap<String, serde_json::Value>, String> {
    let parse = |body: &str, name: &str| -> Result<BTreeMap<String, serde_json::Value>, String> {
        let v: serde_json::Value = serde_json::from_str(body)
            .map_err(|e| format!("the bundled {name} does not parse: {e}"))?;
        Ok(crate::settings::flatten(&v))
    };
    let zt = parse(RECIPE, "ztscan.json")?;
    let lib = parse(LIBRARY_RECIPE, "diann-library.json")?;
    Ok(zt
        .into_iter()
        .filter(|(k, v)| lib.get(k) != Some(v))
        .collect())
}

/// The ZT Scan analysis turned off: every key of [`recipe_overrides`] but the half-width
/// (which a ZT Scan file needs to be read at all), set to its off value (`false`, or 0 for a
/// number). What the console writes when the user clears the analysis; the engine turns these
/// keys on for a ZT Scan run unless they say otherwise.
pub fn off_overrides() -> Result<BTreeMap<String, serde_json::Value>, String> {
    recipe_overrides()?
        .into_iter()
        .filter(|(k, _)| k != "convert.isolation_half_width")
        .map(|(k, v)| match v {
            serde_json::Value::Bool(_) => Ok((k, serde_json::Value::Bool(false))),
            serde_json::Value::Number(_) => Ok((k, serde_json::json!(0))),
            other => Err(format!(
                "the ZT Scan recipe sets {k} to {other}, which has no off value here"
            )),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn zt_census() -> serde_json::Value {
        json!({"ms2_spectra": 1996, "isolation": {
            "ms2_spectra": 1996, "with_offsets": 0, "no_isolation": 0, "target_only": 1996,
            "convert_refuses": true, "scanning_quadrupole": true,
            "suggested_half_width": 1.9, "suggested_half_width_steps": 2.5,
            "layout": {"distinct_targets": 663, "lowest_target": 394.256,
                       "highest_target": 898.271, "median_step": 0.7614,
                       "spectra_per_target": 3.01, "cycle_s": 1.0}}})
    }

    /// The recipe is the imported-library recipe plus exactly the keys measured on ZT Scan.
    #[test]
    fn the_recipe_overrides_are_the_ztscan_keys() {
        let o = recipe_overrides().unwrap();
        let keys: Vec<&str> = o.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            [
                "convert.isolation_half_width",
                "extract.q1_fragments",
                "features.q1_consistency",
                "features.q1_deconvolved",
                "features.q1_fragment_features",
                "features.q1_multiscale",
                "features.q1_precursor",
                "quant.q1_cycle_halfwidth",
                "rescore.shadow_q1",
                "retrace.q1_repick",
                "rt_im_train.q1_calibrate",
            ],
            "{o:?}"
        );
        assert_eq!(o["convert.isolation_half_width"], json!(1.9));
        assert_eq!(o["extract.q1_fragments"], json!(true));
    }

    /// Turning the analysis off writes every key of the recipe but the half-width, off.
    #[test]
    fn the_off_overrides_turn_every_recipe_key_off_but_the_half_width() {
        let off = off_overrides().unwrap();
        let recipe = recipe_overrides().unwrap();
        assert_eq!(off.len(), recipe.len() - 1);
        assert!(!off.contains_key("convert.isolation_half_width"));
        for (k, v) in &off {
            assert!(recipe.contains_key(k), "{k}");
            assert!(v == &json!(false) || v == &json!(0), "{k}: {v}");
        }
        assert_eq!(off["rt_im_train.q1_calibrate"], json!(false));
        assert_eq!(off["quant.q1_cycle_halfwidth"], json!(0));
        // Each one is a setting the engine resolves automatically (`"auto"` or unset).
        let schema = crate::settings::load_schema().unwrap();
        for k in off.keys() {
            let f = schema.fields.iter().find(|f| &f.path == k).unwrap();
            // `"auto"`, or unset (`null`, which the schema spells as text for an optional value).
            let auto = f.default.is_null() || f.default == "auto" || f.default == "null";
            assert!(auto, "{k} defaults to {:?}", f.default);
        }
    }

    /// Every key the recipe sets is a setting the engine's schema knows, so a configuration
    /// derived with it is one the engine accepts.
    #[test]
    fn every_recipe_key_is_in_the_settings_schema() {
        let schema = crate::settings::load_schema().unwrap();
        for k in recipe_overrides().unwrap().keys() {
            assert!(
                schema.fields.iter().any(|f| &f.path == k),
                "{k} is not in configs/config-schema.json"
            );
        }
    }

    /// An mzML is probed and its isolation block returned; a vendor file is not probed; an
    /// unreadable file carries the engine's error; the order is the order given.
    #[test]
    fn the_probe_reads_the_isolation_block_of_each_mzml() {
        let paths: Vec<String> = [
            "/d/a.mzML",
            "/d/b.raw",
            "/d/c.mzml",
            "/d/bad.mzML",
            "/d/e.d",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let census = |p: &str| -> Result<serde_json::Value, String> {
            if p.contains("bad") {
                Err("the engine could not read this mzML".into())
            } else {
                Ok(zt_census())
            }
        };
        let got = probe_all_with(&paths, &census);
        assert_eq!(
            got.iter().map(|p| p.path.as_str()).collect::<Vec<_>>(),
            paths.iter().map(String::as_str).collect::<Vec<_>>()
        );
        assert_eq!(
            got[0].isolation.as_ref().unwrap()["suggested_half_width"],
            1.9
        );
        assert!(got[1].isolation.is_none() && got[1].error.is_none());
        assert_eq!(
            got[2].isolation.as_ref().unwrap()["scanning_quadrupole"],
            true
        );
        assert!(got[3].isolation.is_none());
        assert!(got[3].error.as_deref().unwrap().contains("could not read"));
        assert_eq!(
            got[4],
            Probe {
                path: "/d/e.d".into(),
                ..Probe::default()
            }
        );
        assert!(is_mzml("x.MZML") && !is_mzml("x.wiff2") && !is_mzml("x"));
    }

    #[test]
    fn batch_probe_filters_mzmls_preserves_order_chunks_long_lists_and_propagates_errors() {
        let paths: Vec<String> = [
            "/d/v1.raw",
            "/d/a.mzML",
            "/d/b.mzml",
            "/d/v2.d",
            "/d/bad.mzML",
            "/d/a.mzML",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let mzml_indices = [1usize, 2, 4, 5];

        let single_chunk = batch_chunks(&mzml_indices, &paths, MAX_BATCH_CMD_CHARS);
        assert_eq!(single_chunk, vec![&mzml_indices[..]]);

        // Costs: a.mzML=21, b.mzml=21, bad.mzML=23, a.mzML=21.
        let split_chunks = batch_chunks(&mzml_indices, &paths, 42);
        assert_eq!(
            split_chunks,
            vec![&[1usize, 2][..], &[4usize][..], &[5usize][..]]
        );

        let calls: std::cell::RefCell<Vec<Vec<String>>> = std::cell::RefCell::new(Vec::new());
        let tag = std::cell::Cell::new(0u64);
        let got = probe_all_batch_with(&paths, MAX_BATCH_CMD_CHARS, &|chunk| {
            calls
                .borrow_mut()
                .push(chunk.iter().map(|s| (*s).to_string()).collect());
            Ok(chunk
                .iter()
                .map(|&p| {
                    if p.contains("bad") {
                        Probe {
                            path: p.to_string(),
                            isolation: None,
                            error: Some("no MS2 spectra".into()),
                        }
                    } else {
                        let n = tag.get() + 1;
                        tag.set(n);
                        Probe {
                            path: p.to_string(),
                            isolation: Some(json!({"tag": n})),
                            error: None,
                        }
                    }
                })
                .collect())
        });
        assert_eq!(calls.borrow().len(), 1);
        assert_eq!(
            calls.borrow()[0],
            vec!["/d/a.mzML", "/d/b.mzml", "/d/bad.mzML", "/d/a.mzML"]
        );
        assert_eq!(
            got.iter().map(|p| p.path.as_str()).collect::<Vec<_>>(),
            paths.iter().map(String::as_str).collect::<Vec<_>>()
        );
        assert!(got[0].isolation.is_none() && got[0].error.is_none());
        assert_eq!(got[1].isolation.as_ref().unwrap()["tag"], 1);
        assert_eq!(got[2].isolation.as_ref().unwrap()["tag"], 2);
        assert!(got[3].isolation.is_none() && got[3].error.is_none());
        assert!(got[4].isolation.is_none());
        assert_eq!(got[4].error.as_deref(), Some("no MS2 spectra"));
        assert_eq!(got[5].isolation.as_ref().unwrap()["tag"], 3);

        // Multi-chunk run: error on the first chunk affects only its entries.
        let chunk_calls = std::cell::Cell::new(0usize);
        let chunked = probe_all_batch_with(&paths, 42, &|chunk| {
            let i = chunk_calls.get();
            chunk_calls.set(i + 1);
            if i == 0 {
                return Err("batch failed".into());
            }
            Ok(chunk
                .iter()
                .map(|&p| Probe {
                    path: p.to_string(),
                    isolation: Some(json!({"ok": true})),
                    error: None,
                })
                .collect())
        });
        assert_eq!(chunk_calls.get(), 3);
        assert_eq!(chunked[1].error.as_deref(), Some("batch failed"));
        assert_eq!(chunked[2].error.as_deref(), Some("batch failed"));
        assert_eq!(chunked[4].isolation.as_ref().unwrap()["ok"], true);
        assert_eq!(chunked[5].isolation.as_ref().unwrap()["ok"], true);

        // Incomplete result length falls back to path lookup and marks missing entries.
        let short_paths = vec!["/d/a.mzML".to_string(), "/d/b.mzml".to_string()];
        let incomplete = probe_all_batch_with(&short_paths, MAX_BATCH_CMD_CHARS, &|_| {
            Ok(vec![Probe {
                path: "/d/b.mzml".into(),
                isolation: Some(json!({"ok": true})),
                error: None,
            }])
        });
        assert!(incomplete[0]
            .error
            .as_deref()
            .unwrap_or("")
            .contains("incomplete"));
        assert_eq!(incomplete[1].isolation.as_ref().unwrap()["ok"], true);
    }
}
