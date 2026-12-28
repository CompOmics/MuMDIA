use super::*;
use crate::fdr::target_decoy_q;
use std::collections::HashMap;

#[test]
fn inherited_nn_env_records_only_the_knobs_the_engine_does_not_set() {
    use std::ffi::OsString;
    let vars = [
        ("MUMDIA_NN_SEED", "7"),
        ("PATH", "/usr/bin"),
        ("MUMDIA_NN_FOLDS", "5"),
        ("MUMDIA_NN_PARALLEL", "3"),
        ("MUMDIA_RESCORE_MODEL", "nn"),
        ("MUMDIA_NN_FOLD_KEYS", "/tmp/keys.parquet"),
    ]
    .map(|(k, v)| (OsString::from(k), OsString::from(v)));
    let got = inherited_nn_env(vars);
    let want: Vec<(&str, &str)> = vec![("MUMDIA_NN_PARALLEL", "3"), ("MUMDIA_NN_SEED", "7")];
    assert_eq!(
        got.iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect::<Vec<_>>(),
        want,
        "sorted by name, the engine's own variables left out"
    );
    assert!(inherited_nn_env(Vec::new()).is_empty());
}

#[test]
fn nn_env_set_by_engine_lists_every_variable_run_pin_sidecar_sets() {
    // The list decides what the report calls inherited, so it must name exactly the
    // `MUMDIA_NN_*` literals of `run_pin_sidecar`'s `.env(...)` calls.
    let src = include_str!("../rescore.rs");
    let start = src.find("\nfn run_pin_sidecar(").expect("run_pin_sidecar");
    let body = &src[start..];
    // Its closing brace is the first one in column 0 (the checkout may use CRLF).
    // `\x7d` is that brace, spelled as an escape: `ci/gen_config_reference.py` counts
    // the braces of a `#[cfg(test)]` module without masking string literals, and a
    // bare one here would end its blanking of this module early.
    let body = &body[..body.find("\n\x7d").expect("end of run_pin_sidecar")];
    let mut set: Vec<&str> = body
        .match_indices("\"MUMDIA_NN_")
        .map(|(i, _)| {
            let lit = &body[i + 1..];
            &lit[..lit.find('"').expect("closing quote")]
        })
        .collect();
    set.sort_unstable();
    set.dedup();
    let mut listed = NN_ENV_SET_BY_ENGINE.to_vec();
    listed.sort_unstable();
    assert_eq!(set, listed);
}

fn cfg_with(features: Option<Vec<&str>>, file: Option<&str>) -> RescoreConfig {
    RescoreConfig {
        features: features.map(|v| v.into_iter().map(String::from).collect()),
        features_file: file.map(String::from),
        feature_preset: FeaturePreset::All,
        ..Default::default()
    }
}

/// The prefilter's default columns gain the Q1-consistency columns only when the competed
/// table carries them; an explicit `rescore.prefilter_features` is taken as it is.
#[test]
fn the_prefilter_default_gains_the_q1c_columns_only_when_present() {
    let base: Vec<String> = DEFAULT_PREFILTER_FEATURES
        .iter()
        .map(|s| s.to_string())
        .collect();
    let cfg = RescoreConfig::default();
    assert_eq!(prefilter_columns(&cfg, &base), base);
    let mut with = base.clone();
    with.extend(["q1c_n", "q1c_offset_wmean", "q1c_pred_share"].map(String::from));
    let mut want = base.clone();
    want.extend(["q1c_pred_share", "q1c_offset_wmean"].map(String::from));
    assert_eq!(prefilter_columns(&cfg, &with), want);
    let all_q1c: Vec<String> = base
        .iter()
        .cloned()
        .chain(super::super::q1consist::NAMES.iter().map(|s| s.to_string()))
        .collect();
    let got = prefilter_columns(&cfg, &all_q1c);
    assert_eq!(&got[..base.len()], &base[..]);
    assert_eq!(&got[base.len()..], super::super::q1consist::PREFILTER);
    let explicit = RescoreConfig {
        prefilter_features: Some(vec!["a".to_string()]),
        ..Default::default()
    };
    assert_eq!(
        prefilter_columns(&explicit, &all_q1c),
        vec!["a".to_string()]
    );
}

#[test]
fn the_prefilter_default_gains_the_im_columns_only_when_present() {
    let base: Vec<String> = DEFAULT_PREFILTER_FEATURES
        .iter()
        .map(|s| s.to_string())
        .collect();
    let cfg = RescoreConfig::default();

    let mut only_signed = base.clone();
    only_signed.push("im_error".to_string());
    assert_eq!(prefilter_columns(&cfg, &only_signed), base);

    let all_im: Vec<String> = base
        .iter()
        .cloned()
        .chain(
            super::super::features::im::NAMES
                .iter()
                .map(|s| s.to_string()),
        )
        .collect();
    let got = prefilter_columns(&cfg, &all_im);
    assert_eq!(&got[..base.len()], &base[..]);
    assert_eq!(&got[base.len()..], super::super::features::im::PREFILTER);

    let explicit = RescoreConfig {
        prefilter_features: Some(vec!["a".to_string()]),
        ..Default::default()
    };
    assert_eq!(prefilter_columns(&explicit, &all_im), vec!["a".to_string()]);
}

#[test]
fn compact_preset_is_114_unique_names_and_intersects_the_schema() {
    let names = preset_names(FeaturePreset::Compact).unwrap();
    assert_eq!(names.len(), 114);
    let uniq: std::collections::HashSet<&String> = names.iter().collect();
    assert_eq!(
        uniq.len(),
        114,
        "duplicate name in the embedded compact list"
    );
    let cfg = RescoreConfig {
        feature_preset: FeaturePreset::Compact,
        ..cfg_with(None, None)
    };
    // Schema order is kept and names the table lacks are skipped, not fatal.
    let avail: Vec<String> = ["zz", "rt_error_abs", "coelution_run", "yy"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    assert_eq!(
        resolve_feature_subset(&cfg, &avail).unwrap(),
        vec!["rt_error_abs".to_string(), "coelution_run".to_string()]
    );
    let none: Vec<String> = vec!["zz".to_string()];
    let e = resolve_feature_subset(&cfg, &none).unwrap_err();
    assert!(e.to_string().contains("shares no column"), "{e}");
    // An explicit list wins over the preset.
    let explicit = RescoreConfig {
        feature_preset: FeaturePreset::Compact,
        ..cfg_with(Some(vec!["zz"]), None)
    };
    assert_eq!(
        resolve_feature_subset(&explicit, &avail).unwrap(),
        vec!["zz".to_string()]
    );
}

#[test]
fn feature_subset_projects_in_schema_order_and_defaults_to_all() {
    let avail: Vec<String> = ["a", "b", "c", "d"].iter().map(|s| s.to_string()).collect();
    // No selection: every column, untouched.
    assert_eq!(
        resolve_feature_subset(&cfg_with(None, None), &avail).unwrap(),
        avail
    );
    // A selection is a projection: schema order wins over the order asked for, and
    // duplicates collapse, because the sidecar contract is positional.
    let got = resolve_feature_subset(&cfg_with(Some(vec!["d", "a", "d"]), None), &avail).unwrap();
    assert_eq!(got, vec!["a".to_string(), "d".to_string()]);
}

#[test]
fn feature_subset_rejects_unknown_names_and_bad_configuration() {
    let avail: Vec<String> = ["a", "b"].iter().map(|s| s.to_string()).collect();
    let e = resolve_feature_subset(&cfg_with(Some(vec!["a", "zz"]), None), &avail).unwrap_err();
    assert!(format!("{e}").contains("zz"), "{e}");
    let e = resolve_feature_subset(&cfg_with(Some(vec![]), None), &avail).unwrap_err();
    assert!(format!("{e}").contains("empty"), "{e}");
    let e = resolve_feature_subset(&cfg_with(Some(vec!["a"]), Some("f.txt")), &avail).unwrap_err();
    assert!(format!("{e}").contains("mutually exclusive"), "{e}");
}

#[test]
fn feature_subset_reads_a_list_file_ignoring_blanks_and_comments() {
    let dir = std::env::temp_dir().join("mumdia_fs_subset_test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("feats_{}.txt", std::process::id()));
    std::fs::write(
        &path,
        "# picked by docs/28

b
  c  # trailing note
",
    )
    .unwrap();
    let avail: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
    let got =
        resolve_feature_subset(&cfg_with(None, Some(path.to_str().unwrap())), &avail).unwrap();
    assert_eq!(got, vec!["b".to_string(), "c".to_string()]);
}

#[test]
fn merge_col_moves_the_first_input_and_appends_the_rest() {
    // One input: the destination IS the reader's vector, not a copy of it. Checked on
    // the pointer, because "moved rather than copied" is the whole claim.
    let src = vec![String::from("a"), String::from("b")];
    let ptr = src.as_ptr();
    let mut dst: Vec<String> = Vec::new();
    merge_col(&mut dst, src, 2);
    assert_eq!(dst.as_ptr(), ptr);
    assert_eq!(dst, vec!["a".to_string(), "b".to_string()]);
    // Several inputs: the concatenation is in input order, and the reserve from the
    // footer row count means the appends do not realloc.
    let mut dst: Vec<u32> = Vec::new();
    merge_col(&mut dst, vec![1, 2], 5);
    let after_first = dst.as_ptr();
    merge_col(&mut dst, vec![3], 5);
    merge_col(&mut dst, vec![4, 5], 5);
    assert_eq!(dst, vec![1, 2, 3, 4, 5]);
    assert_eq!(
        dst.as_ptr(),
        after_first,
        "the reserve should have sufficed"
    );
    // An empty first input must not lose the rows of the second.
    let mut dst: Vec<u32> = Vec::new();
    merge_col(&mut dst, Vec::new(), 2);
    merge_col(&mut dst, vec![7, 8], 2);
    assert_eq!(dst, vec![7, 8]);
}

/// A competed-shaped parquet: the named feature columns as nullable f64, values keyed
/// on the row so the concatenation order is checkable, and (when `nulls`) one null per
/// five rows, which the reader must present as NaN.
fn crafted_competed(path: &str, rows: usize, tag: f64, feat_names: &[String], nulls: bool) {
    let cols: Vec<Col> = feat_names
        .iter()
        .enumerate()
        .map(|(j, name)| {
            let v: Vec<Option<f64>> = (0..rows)
                .map(|i| {
                    if nulls && j == 1 && i % 5 == 0 {
                        None
                    } else {
                        Some(tag + i as f64 + j as f64 * 0.125)
                    }
                })
                .collect();
            Col::OptF64(name.clone(), v)
        })
        .collect();
    write_table(path, cols).unwrap();
}

/// One input's worth of `TableFile::str_flat` output, for the tests that feed
/// `FlatStr` directly.
fn flat_parts<S: AsRef<str>>(v: &[S]) -> (Vec<usize>, String) {
    let mut offsets = vec![0usize];
    let mut data = String::new();
    for s in v {
        data.push_str(s.as_ref());
        offsets.push(data.len());
    }
    (offsets, data)
}

fn flat<S: AsRef<str>>(v: &[S]) -> FlatStr {
    let mut f = FlatStr::default();
    f.merge(flat_parts(v), v.len());
    f
}

fn interned_strings<S: AsRef<str>>(v: &[S]) -> InternedStr {
    let mut inter = mumdia_io::table::StrInterner::new();
    let ids: Vec<u32> = v.iter().map(|s| inter.intern(s.as_ref())).collect();
    InternedStr::from_parts(ids, inter.into_values())
}

fn charge_col(v: &[i32]) -> ChargeCol {
    let mut c = ChargeCol::with_capacity(v.len());
    for &x in v {
        c.push_i32(x);
    }
    c
}

fn peak_rank_col(v: &[i32]) -> PeakRankCol {
    let mut p = PeakRankCol::default();
    for &x in v {
        p.push_i32(x);
    }
    p
}

#[test]
fn flat_columns_concatenate_and_gather_like_a_vec_of_strings() {
    // `FlatStr::merge` is the flat counterpart of `merge_col` and is the part of the
    // layout easiest to get subtly wrong: the second input's offsets have to be
    // rebased onto the end of the first input's text. Pinned against what the
    // `Vec<String>` columns did, over the same inputs, including the empty-first-input
    // case `merge_col_moves_the_first_input_and_appends_the_rest` covers.
    let a: Vec<String> = vec!["PEPTIDEK".into(), "".into(), "MKK[+42]R".into()];
    let b: Vec<String> = vec!["ELVIS".into(), "LIVES".into()];
    let total = a.len() + b.len();

    let mut want: Vec<String> = Vec::new();
    merge_col(&mut want, a.clone(), total);
    merge_col(&mut want, b.clone(), total);

    let mut got = FlatStr::default();
    got.merge(flat_parts(&a), total);
    got.merge(flat_parts(&b), total);
    assert_eq!(got.len(), want.len());
    assert_eq!(got.iter().collect::<Vec<_>>(), want, "concatenated rows");
    assert_eq!(got.iter().len(), want.len(), "the iterator is exact-sized");

    // An empty first input must not lose the rows of the second, and must not leave
    // the offsets without their leading zero.
    let mut empty_first = FlatStr::default();
    empty_first.merge(flat_parts::<String>(&[]), 2);
    empty_first.merge(flat_parts(&b), 2);
    assert_eq!(empty_first.iter().collect::<Vec<_>>(), b);

    // `gather` is the top-K collapse's `keep_rows!`, which cloned one `String` per
    // kept row.
    let keep = vec![4usize, 2, 0];
    let gathered = got.gather(&keep);
    let cloned: Vec<String> = keep.iter().map(|&i| want[i].clone()).collect();
    assert_eq!(gathered.iter().collect::<Vec<_>>(), cloned);
    assert_eq!(gathered.len(), 3);
    assert_eq!(
        gathered.data.capacity(),
        gathered.data.len(),
        "gather sizes its text buffer from the kept rows rather than doubling into it"
    );
}

#[test]
fn the_flat_column_reports_capacity_and_shrink_returns_it() {
    // `bytes()` feeds `meta_bytes` and therefore `memlog`, so it has to report what is
    // ALLOCATED. `TableFile::str_flat` builds the text buffer from `String::new()` and
    // appends one value at a time, so it arrives with up to 2x the text it holds in
    // unused capacity; a `bytes()` that reported `len` would under-report exactly the
    // resident cost the flat layout is justified on, and `shrink` is what makes the
    // documented per-row figure a resident figure instead of a lower bound.
    let v: Vec<String> = (0..10_000).map(|i| format!("PEPTIDEK[+16]{i}")).collect();
    let text: usize = v.iter().map(|s| s.len()).sum();
    let mut f = flat(&v);
    assert!(
        f.data.capacity() > text,
        "the row-at-a-time read should leave growth slack: capacity {} for {text} bytes",
        f.data.capacity()
    );
    assert_eq!(
        f.bytes(),
        f.offsets.capacity() * std::mem::size_of::<usize>() + f.data.capacity(),
        "bytes() is capacity, not length"
    );
    let before = f.bytes();
    f.shrink();
    assert!(f.data.capacity() >= text && f.data.capacity() < before);
    assert!(f.bytes() < before);
    assert_eq!(f.iter().collect::<Vec<_>>(), v, "shrink moved no value");
}

#[test]
fn the_flat_metadata_columns_write_the_same_scored_parquet() {
    // The output-equality claim of the flat/bit metadata columns: `psms_scored` must
    // be byte-for-byte the file the `Vec<String>` columns produced. Both arms are
    // written by `write_scored_table` itself, one from the flat columns and one from
    // a `ScoredColumns` whose string arrays are rebuilt the old way, so what is
    // compared is the array construction and nothing else.
    //
    // `label` is the part that could not be reproduced from a bool if the input were
    // not exactly {"target", "decoy"}; the check that guarantees it is pinned
    // separately by `an_unknown_label_is_still_refused_by_its_value`.
    let n = 300usize;
    let dir = std::env::temp_dir().join("mumdia_scored_flat_test");
    std::fs::create_dir_all(&dir).unwrap();
    let pid = std::process::id();
    let pform: Vec<String> = (0..n).map(|i| format!("PEPTIDEK[+16]{i}")).collect();
    let protein: Vec<String> = (0..n)
        .map(|i| format!("sp|P{:05}|PROT_HUMAN;sp|Q{:05}|ALT_HUMAN", i % 37, i % 11))
        .collect();
    let is_decoy: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();

    let charge_vec: Vec<i32> = (0..n).map(|i| 2 + (i % 3) as i32).collect();
    let elo_vec: Vec<f64> = (0..n).map(|i| i as f64 * 0.5 - 1.0).collect();
    let ehi_vec: Vec<f64> = (0..n).map(|i| i as f64 * 0.5 + 1.0).collect();
    let source_vec: Vec<u32> = vec![0; n];
    let rank_vec: Vec<i32> = vec![0; n];
    let columns = |pform: FlatStr, protein: InternedStr| ScoredColumns {
        cid: (0..n as u32).collect(),
        pform: StrCol::Flat(pform),
        charge: charge_col(&charge_vec),
        is_decoy: is_decoy.clone(),
        protein,
        base: (0..n as u32).map(|i| i / 2).collect(),
        apex_rt: (0..n).map(|i| i as f64 * 0.5).collect(),
        elution: ElutionSource::InMemory {
            lo: elo_vec.clone(),
            hi: ehi_vec.clone(),
        },
        scores: (0..n).map(|i| (i % 29) as f64 / 29.0).collect(),
        psm_q: (0..n).map(|i| (i % 97) as f64 / 97.0).collect(),
        peptide_q: (0..n).map(|i| (i % 53) as f64 / 53.0).collect(),
        pg_q: (0..n).map(|i| (i % 41) as f64 / 41.0).collect(),
        prelim: (0..n).map(|i| i as f64).collect(),
        source: SourceRuns::from_slice(&source_vec),
        run_psm_q: (0..n).map(|i| (i % 89) as f64 / 89.0).collect(),
        precursor_q: (0..n).map(|i| (i % 61) as f64 / 61.0).collect(),
        peak_rank: peak_rank_col(&rank_vec),
    };

    let from_flat = dir.join(format!("flat_{pid}.parquet"));
    let rows = write_scored_table(
        from_flat.to_str().unwrap(),
        columns(flat(&pform), interned_strings(&protein)),
    )
    .unwrap();
    assert_eq!(rows, n as u64);

    // The previous construction: `StringArray::from(Vec<String>)` over the same
    // values, including the label text the bit stands for.
    let label: Vec<String> = is_decoy
        .iter()
        .map(|&d| if d { "decoy" } else { "target" }.to_string())
        .collect();
    let from_vecs = dir.join(format!("vecs_{pid}.parquet"));
    {
        use arrow::array::{ArrayRef, Int32Array, StringArray, UInt32Array};
        use std::sync::Arc;
        let c = columns(flat(&pform), interned_strings(&protein));
        let schema = scored_schema();
        let protein_a: ArrayRef = Arc::new(StringArray::from(protein.clone()));
        let q: ArrayRef = Arc::new(Float64Array::from(c.psm_q));
        let arrays: Vec<ArrayRef> = vec![
            Arc::new(UInt32Array::from(c.cid)),
            Arc::new(StringArray::from(pform.clone())),
            Arc::new(Int32Array::from(charge_vec)),
            Arc::new(StringArray::from(label)),
            protein_a.clone(),
            Arc::new(UInt32Array::from(c.base)),
            Arc::new(Float64Array::from(c.apex_rt)),
            Arc::new(Float64Array::from(elo_vec)),
            Arc::new(Float64Array::from(ehi_vec)),
            Arc::new(Float64Array::from(c.scores)),
            q.clone(),
            Arc::new(Float64Array::from(c.peptide_q)),
            protein_a,
            Arc::new(Float64Array::from(c.pg_q)),
            q.clone(),
            Arc::new(Float64Array::from(c.prelim)),
            Arc::new(UInt32Array::from(source_vec)),
            Arc::new(Float64Array::from(c.run_psm_q)),
            q,
            Arc::new(Float64Array::from(c.precursor_q)),
            Arc::new(Int32Array::from(rank_vec)),
        ];
        let batch = arrow::record_batch::RecordBatch::try_new(schema.clone(), arrays).unwrap();
        let mut w =
            mumdia_io::table::BatchWriter::new(from_vecs.to_str().unwrap(), schema).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();
    }
    assert_eq!(
        std::fs::read(&from_flat).unwrap(),
        std::fs::read(&from_vecs).unwrap(),
        "the flat metadata columns must write the identical psms_scored"
    );
}

#[test]
fn a_scored_table_wider_than_one_batch_keeps_every_row_in_order() {
    // `write_scored_table` used to build one record batch over every row. An arrow
    // `StringArray` addresses its values with i32 offsets, so on a pooled table whose
    // concatenated `peptidoform` or `protein` text passes 2 GiB that construction
    // panics inside arrow with `offset overflow` -- which is how a 258,753,296-PSM
    // seven-run rescore died after its worker had finished, at the last write of a
    // 6.7-hour stage. The writer now emits `SCORED_CHUNK_ROWS` rows per batch, the
    // same 65,536 `write_table` uses, so the widest string buffer it ever builds is
    // one chunk of rows rather than the whole table.
    //
    // Two-GiB text is not testable here, so what this pins is the mechanism: more
    // than one batch, every row present, in order, across the boundary. Byte equality
    // with the single-batch file for a table SMALLER than a chunk is pinned by
    // `the_flat_metadata_columns_write_the_same_scored_parquet` above.
    let n = SCORED_CHUNK_ROWS + 7;
    let pform: Vec<String> = (0..n).map(|i| format!("PEPTIDE{i}")).collect();
    let protein: Vec<String> = (0..n).map(|i| format!("sp|P{i:07}|PROT")).collect();
    let c = ScoredColumns {
        cid: (0..n as u32).collect(),
        pform: StrCol::Flat(flat(&pform)),
        charge: charge_col(&vec![2; n]),
        is_decoy: (0..n).map(|i| i % 2 == 0).collect(),
        protein: interned_strings(&protein),
        base: (0..n as u32).collect(),
        apex_rt: (0..n).map(|i| i as f64).collect(),
        elution: ElutionSource::InMemory {
            lo: vec![0.0; n],
            hi: vec![1.0; n],
        },
        scores: (0..n).map(|i| i as f64).collect(),
        psm_q: vec![0.5; n],
        peptide_q: vec![0.5; n],
        pg_q: vec![0.5; n],
        prelim: vec![0.0; n],
        source: SourceRuns::from_slice(&vec![0; n]),
        run_psm_q: vec![0.5; n],
        precursor_q: vec![0.5; n],
        peak_rank: PeakRankCol::AllZero(n),
    };
    let path = scratch("chunked_scored.parquet");
    let rows = write_scored_table(&path, c).unwrap();
    assert_eq!(rows, n as u64);

    let t = mumdia_io::table::TableFile::open(&path).unwrap();
    let (off, txt) = t.str_flat("peptidoform").unwrap();
    assert_eq!(off.len(), n + 1, "one offset per row plus the terminator");
    let row = |i: usize| &txt[off[i]..off[i + 1]];
    // The chunk boundary itself, and the short final batch after it.
    assert_eq!(row(0), "PEPTIDE0");
    assert_eq!(
        row(SCORED_CHUNK_ROWS - 1),
        format!("PEPTIDE{}", SCORED_CHUNK_ROWS - 1)
    );
    assert_eq!(
        row(SCORED_CHUNK_ROWS),
        format!("PEPTIDE{SCORED_CHUNK_ROWS}")
    );
    assert_eq!(row(n - 1), format!("PEPTIDE{}", n - 1));
    let (poff, ptxt) = t.str_flat("protein").unwrap();
    assert_eq!(
        &ptxt[poff[n - 1]..poff[n]],
        format!("sp|P{:07}|PROT", n - 1)
    );
}

fn scratch(name: &str) -> String {
    let dir = std::env::temp_dir().join("mumdia_rescore_stream_test");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(format!("{}_{name}", std::process::id()))
        .to_str()
        .unwrap()
        .to_string()
}

/// Under a prefilter mask the feature stream hands out exactly the kept rows of the
/// unmasked matrix, in order, every value bit for bit, across inputs and batches, and
/// numbers them densely.
#[test]
fn a_masked_feature_stream_is_the_kept_rows_of_the_matrix() {
    let names: Vec<String> = ["f0", "f1", "f2"].iter().map(|s| s.to_string()).collect();
    let a = scratch("mask_a.parquet");
    let b = scratch("mask_b.parquet");
    crafted_competed(&a, 7, 100.0, &names, false);
    crafted_competed(&b, 5, 900.0, &names, false);
    let competed = vec![a, b];
    let (full, bad_full) = load_feature_matrix(&competed, &names, 12, None).unwrap();
    assert!(bad_full.is_none());
    let keep: Vec<bool> = (0..12).map(|i| i % 3 != 1).collect();
    let kept: Vec<usize> = (0..12).filter(|&i| keep[i]).collect();
    let (m, bad_m) = load_feature_matrix(&competed, &names, kept.len(), Some(&keep)).unwrap();
    assert!(bad_m.is_none());
    assert_eq!(m.rows(), kept.len());
    for (k, &i) in kept.iter().enumerate() {
        assert_eq!(
            m.row(k).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            full.row(i).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "kept row {k} is source row {i}"
        );
    }
    let mut firsts = Vec::new();
    for_each_feature_batch_with(
        &competed,
        &names,
        &mumdia_io::table::ScanOptions::default(),
        |_| 2,
        Some(&keep),
        |b| {
            firsts.push((b.first_row, b.rows));
            Ok(())
        },
    )
    .unwrap();
    let mut next = 0;
    for (first, rows) in firsts {
        assert_eq!(first, next, "dense numbering of the kept rows");
        next += rows;
    }
    assert_eq!(next, kept.len());
    // A mask shorter than the rows read is an error, not a silent truncation.
    let short = vec![true; 5];
    assert!(load_feature_matrix(&competed, &names, 5, Some(&short)).is_err());
}

#[test]
fn streamed_feature_rows_are_the_matrix_rows() {
    // The streamed handoff never builds a `FeatureMatrix`, so the equality that has to
    // hold is between what `for_each_feature_row` yields and what the matrix would have
    // held: same values, same flat order across several inputs, same null policy.
    let names: Vec<String> = ["f0", "f1", "f2"].iter().map(|s| s.to_string()).collect();
    let a = scratch("cmp_a.parquet");
    let b = scratch("cmp_b.parquet");
    crafted_competed(&a, 7, 100.0, &names, false);
    crafted_competed(&b, 5, 900.0, &names, true);
    let competed = vec![a, b];

    let (m, bad) = load_feature_matrix(&competed, &names, 12, None).unwrap();
    assert_eq!(m.rows(), 12);
    let mut seen: Vec<(usize, Vec<f32>)> = Vec::new();
    for_each_feature_row(&competed, &names, |i, v| {
        seen.push((i, v.to_vec()));
        Ok(())
    })
    .unwrap();
    assert_eq!(seen.len(), 12);
    for (i, values) in &seen {
        assert_eq!(*i, seen[*i].0, "flat row index must be dense and ascending");
        assert_eq!(
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            m.row(*i).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "row {i}"
        );
    }
    // Row 7 is the first row of the second input, and its f1 is the null: NaN in both
    // paths, and the validation that runs inside the stream finds the same row the
    // matrix scan does.
    assert!(seen[7].1[1].is_nan());
    assert_eq!(m.find_non_finite(), Some((7, 1)));
    let (br, bc, bv) = bad.expect("inline batch scan finds the same null");
    assert_eq!((br, bc), (7, 1));
    assert!(bv.is_nan());
    // The batch form's own scan finds it too, in the batch that holds it and in no
    // earlier one.
    let mut found = Vec::new();
    for_each_feature_batch(&competed, &names, None, |b| {
        found.push((b.first_row, b.first_non_finite()));
        Ok(())
    })
    .unwrap();
    assert_eq!(found.len(), 2);
    assert_eq!(found[0], (0, None));
    assert_eq!(found[1].0, 7);
    let (row, col, v) = found[1].1.expect("the null is found");
    assert_eq!((row, col), (7, 1));
    assert!(v.is_nan());
}

#[test]
fn the_first_non_finite_value_of_a_batch_is_the_row_major_first() {
    // Two offending cells in one batch: the earlier row wins whatever its column, and
    // within a row the lower column, as `values.iter().position(..)` on the first
    // offending row picked it. An f64 that overflows f32 counts, because the check is
    // on the narrowed value.
    let path = scratch("fnf.parquet");
    let big = f64::MAX;
    write_table(
        &path,
        vec![
            Col::F64("a".into(), vec![0.0, 1.0, 2.0, f64::NAN, 4.0]),
            Col::F64("b".into(), vec![0.0, 1.0, big, 3.0, 4.0]),
            Col::F64("c".into(), vec![0.0, 1.0, f64::INFINITY, 3.0, 4.0]),
        ],
    )
    .unwrap();
    let names: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
    let mut got = None;
    for_each_feature_batch(std::slice::from_ref(&path), &names, None, |b| {
        got = b.first_non_finite();
        Ok(())
    })
    .unwrap();
    let (row, col, v) = got.expect("found");
    assert_eq!((row, col), (2, 1));
    assert!(v.is_infinite(), "f64::MAX narrows to infinity: {v}");
    // And the row stream agrees.
    let mut first = None;
    for_each_feature_row(&[path], &names, |i, values| {
        if first.is_none() {
            if let Some(c) = values.iter().position(|v| !v.is_finite()) {
                first = Some((i, c));
            }
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(first, Some((2, 1)));
}

#[test]
fn the_matrix_filled_from_batches_is_the_matrix_filled_from_rows() {
    let names: Vec<String> = ["f0", "f1", "f2"].iter().map(|s| s.to_string()).collect();
    let a = scratch("mfb_a.parquet");
    let b = scratch("mfb_b.parquet");
    crafted_competed(&a, 2_500, 100.0, &names, false);
    crafted_competed(&b, 1_300, 900.0, &names, true);
    let competed = vec![a, b];
    let (m, _) = load_feature_matrix(&competed, &names, 3_800, None).unwrap();
    let mut rows = FeatureMatrix::with_capacity(3_800, names.len());
    for_each_feature_row(&competed, &names, |_, v| {
        rows.push_row(v);
        Ok(())
    })
    .unwrap();
    let rows = rows.finish().unwrap();
    assert_eq!(m.rows(), rows.rows());
    for i in 0..m.rows() {
        assert_eq!(
            m.row(i).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            rows.row(i).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "row {i}"
        );
    }
}

#[test]
fn the_tiled_transpose_is_the_serial_one() {
    for (nf, k) in [
        (1usize, 1usize),
        (3, 7),
        (16, 5),
        (17, 9),
        (40, 33),
        (387, 11),
    ] {
        let stage: Vec<f32> = (0..nf * k).map(|x| x as f32 * 0.5 - 7.0).collect();
        let want: Vec<Vec<f32>> = (0..nf)
            .map(|fi| (0..k).map(|r| stage[r * nf + fi]).collect())
            .collect();
        assert_eq!(transpose_block(&stage, nf, k), want, "{nf} x {k}");
    }
}

#[test]
fn the_string_column_is_the_vec_of_strings_column() {
    use arrow::array::StringArray;
    let want = StringArray::from(
        (0..5)
            .map(|i| format!("psm_{}", 40 + i))
            .collect::<Vec<_>>(),
    );
    let got = string_column(5, 1, |r, s| {
        use std::fmt::Write as _;
        let _ = write!(s, "psm_{}", 40 + r);
    })
    .unwrap();
    assert_eq!(got, want);
    let empty = string_column(0, 12, |_, _| {}).unwrap();
    assert_eq!(empty.len(), 0);
}

#[test]
fn every_read_mode_streams_the_same_feature_rows() {
    // The plain reader, with or without its parallel column groups, and any batch size
    // have to hand the closure the same rows: the handoff and the matrix are
    // built from them one at a time.
    let names: Vec<String> = ["f0", "f1", "f2"].iter().map(|s| s.to_string()).collect();
    let a = scratch("modes_a.parquet");
    let b = scratch("modes_b.parquet");
    crafted_competed(&a, 7, 100.0, &names, false);
    crafted_competed(&b, 5, 900.0, &names, true);
    let competed = vec![a, b];
    let collect = |scan: &mumdia_io::table::ScanOptions, rows: usize| {
        let mut seen: Vec<(usize, Vec<u32>)> = Vec::new();
        for_each_feature_row_with(
            &competed,
            &names,
            scan,
            |_| rows,
            |i, v| {
                seen.push((i, v.iter().map(|x| x.to_bits()).collect()));
                Ok(())
            },
        )
        .unwrap();
        seen
    };
    let reference = collect(&mumdia_io::table::ScanOptions::default(), 16_384);
    assert_eq!(reference.len(), 12);
    for scan in [
        mumdia_io::table::ScanOptions::default().with_decode_threads(2),
        mumdia_io::table::ScanOptions::default().with_decode_threads(3),
    ] {
        for rows in [1, 3, 16_384] {
            assert_eq!(collect(&scan, rows), reference, "{scan:?}, {rows} rows");
        }
    }
}

#[test]
fn the_streamed_handoff_is_byte_identical_to_the_handoff_from_the_matrix() {
    // The claim of the streaming change: the sidecar receives exactly the file it
    // received when the engine materialised the whole feature matrix first. Both
    // encodings, several inputs, and a batch small enough to force several parquet
    // blocks with a block boundary inside the second input.
    let names: Vec<String> = ["f0", "f1", "f2"].iter().map(|s| s.to_string()).collect();
    let a = scratch("hs_a.parquet");
    let b = scratch("hs_b.parquet");
    crafted_competed(&a, 7, 100.0, &names, false);
    crafted_competed(&b, 5, 900.0, &names, true);
    let competed = vec![a, b];
    let n = 12;
    let is_decoy: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
    let pform = StrCol::Flat(flat(
        &(0..n).map(|i| format!("PEPTIDEK/{i}")).collect::<Vec<_>>(),
    ));
    let protein = StrCol::Flat(flat(
        &(0..n).map(|i| format!("sp|P{i:05}|X")).collect::<Vec<_>>(),
    ));
    let mz: Vec<f64> = (0..n).map(|i| 400.0 + i as f64 * 1.5).collect();
    let (m, _) = load_feature_matrix(&competed, &names, n, None).unwrap();

    for use_pq in [true, false] {
        let from_matrix = SidecarPaths {
            handoff: scratch(if use_pq { "m.parquet" } else { "m.pin" }),
            out: String::new(),
            foldkeys: String::new(),
            kind: HandoffKind::parquet_if(use_pq),
        };
        let from_stream = SidecarPaths {
            handoff: scratch(if use_pq { "s.parquet" } else { "s.pin" }),
            out: String::new(),
            foldkeys: String::new(),
            kind: HandoffKind::parquet_if(use_pq),
        };
        let meta = HandoffMeta::Pin {
            is_decoy: &is_decoy,
            pform: &pform,
            protein: &protein,
            mz: &mz,
        };
        let mut w = HandoffWriter::new(&from_matrix, &names, meta)
            .unwrap()
            .with_block_rows(5);
        for i in 0..n {
            w.push_row(i, m.row(i)).unwrap();
        }
        assert_eq!(w.finish().unwrap(), n as u64);

        let meta = HandoffMeta::Pin {
            is_decoy: &is_decoy,
            pform: &pform,
            protein: &protein,
            mz: &mz,
        };
        let mut w = HandoffWriter::new(&from_stream, &names, meta)
            .unwrap()
            .with_block_rows(5);
        for_each_feature_row(&competed, &names, |i, v| w.push_row(i, v)).unwrap();
        assert_eq!(w.finish().unwrap(), n as u64);

        let reference = std::fs::read(&from_matrix.handoff).unwrap();
        assert_eq!(
            reference,
            std::fs::read(&from_stream.handoff).unwrap(),
            "handoff differs (parquet = {use_pq})"
        );

        // The batch form the stage uses: whole decoded batches staged column by column,
        // with batches smaller than, straddling and larger than the 5-row blocks.
        for scan in [mumdia_io::table::ScanOptions::default()] {
            for batch in [1usize, 3, 16_384] {
                let from_batches = SidecarPaths {
                    handoff: scratch(if use_pq { "b.parquet" } else { "b.pin" }),
                    out: String::new(),
                    foldkeys: String::new(),
                    kind: HandoffKind::parquet_if(use_pq),
                };
                let meta = HandoffMeta::Pin {
                    is_decoy: &is_decoy,
                    pform: &pform,
                    protein: &protein,
                    mz: &mz,
                };
                let mut w = HandoffWriter::new(&from_batches, &names, meta)
                    .unwrap()
                    .with_block_rows(5);
                for_each_feature_batch_with(
                    &competed,
                    &names,
                    &scan,
                    |_| batch,
                    None,
                    |b| w.push_batch(b),
                )
                .unwrap();
                assert_eq!(w.finish().unwrap(), n as u64);
                assert_eq!(
                    reference,
                    std::fs::read(&from_batches.handoff).unwrap(),
                    "batch handoff differs (parquet = {use_pq}, {batch}-row batches, {scan:?})"
                );
            }
        }
    }
    // And the PIN really is the PIN contract: header, then one row per PSM.
    let pin = scratch("m.pin");
    let text = std::fs::read_to_string(&pin).unwrap();
    assert!(text
        .starts_with("SpecId\tLabel\tScanNr\tExpMass\tCalcMass\tf0\tf1\tf2\tPeptide\tProteins\n"));
    assert_eq!(text.lines().count(), n + 1);
    assert!(text.lines().nth(1).unwrap().starts_with("psm_0\t-1\t0\t"));
}

/// A competed-shaped parquet whose feature column `j` is Float64 when `wide[j]` and
/// Float32 (the same value, `v as f32`) otherwise. The values are not representable in
/// f32, so a column that was not narrowed, or narrowed differently, shows. Column 1
/// carries one null per five rows when `nulls`.
fn crafted_competed_widths(
    path: &str,
    rows: usize,
    tag: f64,
    feat_names: &[String],
    wide: &[bool],
    nulls: bool,
) {
    let cols: Vec<Col> = feat_names
        .iter()
        .enumerate()
        .map(|(j, name)| {
            let v: Vec<Option<f64>> = (0..rows)
                .map(|i| {
                    if nulls && j == 1 && i % 5 == 0 {
                        None
                    } else {
                        Some(tag + i as f64 * 0.1 + j as f64 * 0.013)
                    }
                })
                .collect();
            if wide[j] {
                Col::OptF64(name.clone(), v)
            } else {
                Col::OptF32(
                    name.clone(),
                    v.into_iter().map(|x| x.map(|x| x as f32)).collect(),
                )
            }
        })
        .collect();
    write_table(path, cols).unwrap();
}

#[test]
fn a_pool_of_both_feature_widths_is_the_pool_of_narrowed_tables() {
    // `rescore --competed old_v3.parquet new_v4.parquet`: one input stores every
    // feature as f64, the other most of them as f32 and one as f64. The widths are
    // chosen per batch, so the matrix and every handoff encoding are built from a
    // stream that changes width between inputs. They must be exactly what the same
    // pool gives when the old input is first narrowed into the new layout.
    let names: Vec<String> = ["f0", "f1", "f2"].iter().map(|s| s.to_string()).collect();
    let old = scratch("mw_old_v3.parquet");
    let old_narrowed = scratch("mw_old_as_v4.parquet");
    let new = scratch("mw_new_v4.parquet");
    let v4 = [true, false, false];
    crafted_competed_widths(&old, 7, 100.0, &names, &[true, true, true], true);
    crafted_competed_widths(&old_narrowed, 7, 100.0, &names, &v4, true);
    crafted_competed_widths(&new, 5, 900.0, &names, &v4, true);
    let mixed = vec![old, new.clone()];
    let narrowed = vec![old_narrowed, new];
    let n = 12;
    let is_decoy: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
    let pform = StrCol::Flat(flat(
        &(0..n).map(|i| format!("PEPTIDEK/{i}")).collect::<Vec<_>>(),
    ));
    let protein = StrCol::Flat(flat(
        &(0..n).map(|i| format!("sp|P{i:05}|X")).collect::<Vec<_>>(),
    ));
    let mz: Vec<f64> = (0..n).map(|i| 400.0 + i as f64 * 1.5).collect();
    let fold_key: Vec<u32> = (0..n as u32).collect();

    let bits = |m: &FeatureMatrix| -> Vec<u32> {
        (0..m.rows())
            .flat_map(|i| m.row(i).iter().map(|v| v.to_bits()).collect::<Vec<_>>())
            .collect()
    };
    let (m_mixed, bad_mixed) = load_feature_matrix(&mixed, &names, n, None).unwrap();
    let (m_narrowed, bad_narrowed) = load_feature_matrix(&narrowed, &names, n, None).unwrap();
    assert_eq!(bits(&m_mixed), bits(&m_narrowed), "the matrix differs");
    assert_eq!(m_mixed.find_non_finite(), Some((0, 1)), "the null is NaN");
    assert_eq!(m_narrowed.find_non_finite(), Some((0, 1)));
    assert!(matches!(bad_mixed, Some((0, 1, v)) if v.is_nan()));
    assert!(matches!(bad_narrowed, Some((0, 1, v)) if v.is_nan()));

    // Every file one handoff writes, read back.
    let files = |paths: &SidecarPaths| -> Vec<Vec<u8>> {
        match paths.raw_files() {
            Some((matrix, meta)) => {
                vec![std::fs::read(matrix).unwrap(), std::fs::read(meta).unwrap()]
            }
            None => vec![std::fs::read(&paths.handoff).unwrap()],
        }
    };
    for (kind, ext) in [
        (HandoffKind::Parquet, "parquet"),
        (HandoffKind::Pin, "pin"),
        (HandoffKind::Raw, "features.raw.json"),
    ] {
        for batch in [1usize, 3, 16_384] {
            let write = |competed: &[String], tag: &str| -> Vec<Vec<u8>> {
                let paths = SidecarPaths {
                    handoff: scratch(&format!("mw_{tag}_{batch}.{ext}")),
                    out: String::new(),
                    foldkeys: String::new(),
                    kind,
                };
                let meta = if kind == HandoffKind::Raw {
                    HandoffMeta::Raw {
                        is_decoy: &is_decoy,
                        fold_key: &fold_key,
                        dropped_constant_cols: &[],
                    }
                } else {
                    HandoffMeta::Pin {
                        is_decoy: &is_decoy,
                        pform: &pform,
                        protein: &protein,
                        mz: &mz,
                    }
                };
                let mut w = HandoffWriter::new(&paths, &names, meta)
                    .unwrap()
                    .with_block_rows(5);
                for_each_feature_batch_with(
                    competed,
                    &names,
                    &mumdia_io::table::ScanOptions::default(),
                    |_| batch,
                    None,
                    |b| w.push_batch(b),
                )
                .unwrap();
                assert_eq!(w.finish().unwrap(), n as u64);
                files(&paths)
            };
            assert!(
                write(&mixed, "mixed") == write(&narrowed, "narrowed"),
                "{ext} handoff of a mixed-width pool differs ({batch}-row batches)"
            );
        }
    }
}

/// Parse a C-order `<f4` `.npy` written by `npy_header`: (rows, cols, values).
fn read_npy_f32(path: &str) -> (usize, usize, Vec<f32>) {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(
        &bytes[..8],
        b"\x93NUMPY\x01\x00",
        "npy magic and version 1.0"
    );
    let hl = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    assert_eq!((10 + hl) % 64, 0, "the header is padded to 64 bytes");
    let header = std::str::from_utf8(&bytes[10..10 + hl]).unwrap();
    assert!(header.contains("'descr': '<f4'") && header.contains("'fortran_order': False"));
    assert!(header.ends_with('\n'));
    let shape = &header[header.find("'shape': (").unwrap() + 10..];
    let shape = &shape[..shape.find(')').unwrap()];
    let dims: Vec<usize> = shape
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .map(|x| x.parse().unwrap())
        .collect();
    let data = &bytes[10 + hl..];
    let values: Vec<f32> = data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(
        values.len(),
        dims[0] * dims[1],
        "the data is the declared shape"
    );
    (dims[0], dims[1], values)
}

/// Read a RawHandoff v2 `meta.parquet`, asserting its exact `[Label: Int8, fold_key: UInt32]` schema.
fn read_raw_meta_v2(path: &str) -> (Vec<i8>, Vec<u32>) {
    use arrow::array::{Int8Array, UInt32Array};
    use arrow::datatypes::DataType;
    let t = TableFile::open(path).unwrap();
    assert_eq!(t.column_names(), ["Label", "fold_key"]);
    let mut labels = Vec::new();
    let mut keys = Vec::new();
    let mut saw_schema = false;
    for batch in t.batches(None, 1024).unwrap() {
        let batch = batch.unwrap();
        if !saw_schema {
            assert_eq!(batch.schema().field(0).data_type(), &DataType::Int8);
            assert_eq!(batch.schema().field(1).data_type(), &DataType::UInt32);
            saw_schema = true;
        }
        let lab = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int8Array>()
            .expect("Label is Int8");
        let fk = batch
            .column(1)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .expect("fold_key is UInt32");
        assert_eq!(lab.null_count(), 0);
        assert_eq!(fk.null_count(), 0);
        labels.extend((0..batch.num_rows()).map(|i| lab.value(i)));
        keys.extend((0..batch.num_rows()).map(|i| fk.value(i)));
    }
    (labels, keys)
}

#[test]
fn the_raw_handoff_holds_the_parquet_handoffs_rows() {
    // `rescore.handoff = raw`: v2 carries the exact feature matrix of the parquet handoff
    // (from the matrix path and from the stream at batch sizes around the parquet blocks),
    // a 2-column `[Label: Int8, fold_key: UInt32]` metadata table, and a description
    // naming them with version 2, `dropped_constant_cols`, and each feature's range.
    let names: Vec<String> = ["f0", "f1", "f2"].iter().map(|s| s.to_string()).collect();
    let a = scratch("raw_a.parquet");
    let b = scratch("raw_b.parquet");
    crafted_competed(&a, 7, 100.0, &names, false);
    crafted_competed(&b, 5, 900.0, &names, true);
    let competed = vec![a, b];
    let n = 12;
    let is_decoy: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
    let pform = StrCol::Flat(flat(
        &(0..n).map(|i| format!("PEPTIDEK/{i}")).collect::<Vec<_>>(),
    ));
    let protein = StrCol::Flat(flat(
        &(0..n).map(|i| format!("sp|P{i:05}|X")).collect::<Vec<_>>(),
    ));
    let mz: Vec<f64> = (0..n).map(|i| 400.0 + i as f64 * 1.5).collect();
    let fold_key: Vec<u32> = (0..n as u32).collect();
    let (m, _) = load_feature_matrix(&competed, &names, n, None).unwrap();

    let parquet = SidecarPaths {
        handoff: scratch("rawref.features.parquet"),
        out: String::new(),
        foldkeys: String::new(),
        kind: HandoffKind::Parquet,
    };
    let pin_meta = HandoffMeta::Pin {
        is_decoy: &is_decoy,
        pform: &pform,
        protein: &protein,
        mz: &mz,
    };
    let mut w = HandoffWriter::new(&parquet, &names, pin_meta)
        .unwrap()
        .with_block_rows(5);
    for i in 0..n {
        w.push_row(i, m.row(i)).unwrap();
    }
    w.finish().unwrap();
    let reference = TableFile::open(&parquet.handoff).unwrap();
    let want_labels: Vec<i8> = is_decoy.iter().map(|&d| if d { -1 } else { 1 }).collect();

    let check = |paths: &SidecarPaths, what: &str| {
        let (matrix, meta) = paths.raw_files().unwrap();
        let (rows, cols, values) = read_npy_f32(&matrix);
        assert_eq!((rows, cols), (n, names.len()), "{what}");
        for (j, name) in names.iter().enumerate() {
            let want = reference.f32(name).unwrap();
            let got: Vec<f32> = (0..n).map(|i| values[i * cols + j]).collect();
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{what}: feature {name}"
            );
        }
        let (got_labels, got_keys) = read_raw_meta_v2(&meta);
        assert_eq!(got_labels, want_labels, "{what}: Label");
        assert_eq!(got_keys, fold_key, "{what}: fold_key");
        let desc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&paths.handoff).unwrap()).unwrap();
        assert_eq!(desc["format"], json!(RAW_HANDOFF_FORMAT));
        assert_eq!(desc["version"], json!(2));
        assert_eq!(desc["version"], json!(RAW_HANDOFF_VERSION));
        assert_eq!(desc["rows"], json!(n));
        assert_eq!(desc["features"], json!(names));
        assert_eq!(desc["dropped_constant_cols"], json!([]));
        assert_eq!(desc["row_group_rows"], json!(HANDOFF_ROW_GROUP_ROWS));
        assert_eq!(
            desc["features_file"].as_str().unwrap(),
            std::path::Path::new(&matrix)
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
        );
        for (j, name) in names.iter().enumerate() {
            let col = reference.f32(name).unwrap();
            let lo = col.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = col.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(
                desc["min"][j].as_f64().unwrap(),
                f64::from(lo),
                "{what}: {name}"
            );
            assert_eq!(
                desc["max"][j].as_f64().unwrap(),
                f64::from(hi),
                "{what}: {name}"
            );
        }
    };

    let raw_paths = |tag: &str| SidecarPaths {
        handoff: scratch(&format!("raw_{tag}.features.raw.json")),
        out: String::new(),
        foldkeys: String::new(),
        kind: HandoffKind::Raw,
    };
    let from_matrix = raw_paths("matrix");
    fn raw_meta<'a>(dec: &'a [bool], fold_key: &'a [u32]) -> HandoffMeta<'a> {
        HandoffMeta::Raw {
            is_decoy: dec,
            fold_key,
            dropped_constant_cols: &[],
        }
    }
    let mut w = HandoffWriter::new(&from_matrix, &names, raw_meta(&is_decoy, &fold_key)).unwrap();
    for i in 0..n {
        w.push_row(i, m.row(i)).unwrap();
    }
    assert_eq!(w.finish().unwrap(), n as u64);
    check(&from_matrix, "from the matrix");
    for batch in [1usize, 3, 5, 16_384] {
        let from_batches = raw_paths(&format!("b{batch}"));
        let mut w =
            HandoffWriter::new(&from_batches, &names, raw_meta(&is_decoy, &fold_key)).unwrap();
        for_each_feature_batch_with(
            &competed,
            &names,
            &mumdia_io::table::ScanOptions::default(),
            |_| batch,
            None,
            |b| w.push_batch(b),
        )
        .unwrap();
        assert_eq!(w.finish().unwrap(), n as u64);
        check(&from_batches, &format!("{batch}-row batches"));
        assert!(
            std::fs::read(from_batches.raw_files().unwrap().0).unwrap()
                == std::fs::read(from_matrix.raw_files().unwrap().0).unwrap(),
            "the matrix does not depend on the batch size"
        );
    }
    // Every file of the invocation is named for the cleanup.
    assert_eq!(from_matrix.files().len(), 5);
    assert_eq!(from_matrix.format(), HandoffFormat::Raw);
    // A writer that is told fewer rows than it is given refuses to describe the file.
    let short = raw_paths("short");
    let mut w = HandoffWriter::new(&short, &names, raw_meta(&is_decoy[..5], &fold_key)).unwrap();
    for i in 0..n {
        w.push_row(i, m.row(i)).unwrap();
    }
    let e = w.finish().unwrap_err().to_string();
    assert!(e.contains("declares 5 rows and 12"), "{e}");
    assert!(!std::path::Path::new(&short.handoff).exists());
}

/// Per-feature (min, max) of a parquet handoff from its footer: the minimum of the
/// row groups' minima and the maximum of their maxima, as the NN worker's
/// `constant_columns` folds them with Python's `min` / `max`.
fn footer_ranges(path: &str, names: &[String]) -> Vec<(f32, f32)> {
    use parquet::file::reader::{FileReader, SerializedFileReader};
    use parquet::file::statistics::Statistics;
    let r = SerializedFileReader::new(std::fs::File::open(path).unwrap()).unwrap();
    let md = r.metadata();
    assert!(md.num_row_groups() > 1, "the test needs several row groups");
    names
        .iter()
        .map(|name| {
            let mut range: Option<(f32, f32)> = None;
            for g in 0..md.num_row_groups() {
                let rg = md.row_group(g);
                let col = (0..rg.num_columns())
                    .map(|c| rg.column(c))
                    .find(|c| c.column_descr().name() == name)
                    .unwrap();
                let Some(Statistics::Float(st)) = col.statistics() else {
                    panic!("{name}: no float statistics in row group {g}");
                };
                let (lo, hi) = (*st.min_opt().unwrap(), *st.max_opt().unwrap());
                range = Some(match range {
                    None => (lo, hi),
                    Some((a, b)) => (if lo < a { lo } else { a }, if hi > b { hi } else { b }),
                });
            }
            range.unwrap()
        })
        .collect()
}

#[test]
fn the_raw_descriptions_range_decides_constants_as_the_parquet_footer_does() {
    // The worker drops a constant column from the parquet footer's statistics, and from
    // the raw description's min/max, so the two handoffs score the same only if both
    // give every feature the same range. The corners: signed zeros (the parquet writer
    // stores a zero minimum as -0.0 and a zero maximum as +0.0, the engine keeps the
    // sign it saw), float32 subnormals (which flush-to-zero reads as 0 on both sides)
    // and several row groups. Both handoffs are written from the same decoded batches,
    // as the streamed path writes them.
    let names: Vec<String> = [
        "pos_zero",
        "mixed_zero",
        "zero_subnormal",
        "neg_subnormal",
        "normal",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let rg = HANDOFF_ROW_GROUP_ROWS;
    let n = rg + 1_000;
    let tiny = f32::from_bits(1);
    let value = |j: usize, i: usize| -> f64 {
        let v: f32 = match j {
            0 => 0.0,
            1 => {
                if i < rg {
                    -0.0
                } else {
                    0.0
                }
            }
            2 => {
                if i == rg + 7 {
                    tiny
                } else if i == 3 {
                    -0.0
                } else {
                    0.0
                }
            }
            3 => {
                if i == 11 {
                    -f32::from_bits(3)
                } else {
                    0.0
                }
            }
            _ => i as f32 * 0.5 - 7.0,
        };
        f64::from(v)
    };
    let competed = scratch("ranges_competed.parquet");
    write_table(
        &competed,
        names
            .iter()
            .enumerate()
            .map(|(j, name)| Col::F64(name.clone(), (0..n).map(|i| value(j, i)).collect()))
            .collect(),
    )
    .unwrap();
    let is_decoy: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
    let pform = StrCol::Flat(flat(
        &(0..n).map(|i| format!("PEPTIDEK/{i}")).collect::<Vec<_>>(),
    ));
    let protein = StrCol::Flat(flat(&vec!["sp|P00001|X"; n]));
    let mz = vec![500.0f64; n];
    let fold_key: Vec<u32> = (0..n as u32).collect();
    let write = |kind: HandoffKind, name: &str| -> SidecarPaths {
        let paths = SidecarPaths {
            handoff: scratch(name),
            out: String::new(),
            foldkeys: String::new(),
            kind,
        };
        let meta = if kind == HandoffKind::Raw {
            HandoffMeta::Raw {
                is_decoy: &is_decoy,
                fold_key: &fold_key,
                dropped_constant_cols: &[],
            }
        } else {
            HandoffMeta::Pin {
                is_decoy: &is_decoy,
                pform: &pform,
                protein: &protein,
                mz: &mz,
            }
        };
        let mut w = HandoffWriter::new(&paths, &names, meta).unwrap();
        for_each_feature_batch_with(
            std::slice::from_ref(&competed),
            &names,
            &mumdia_io::table::ScanOptions::default(),
            |_| 16_384,
            None,
            |b| w.push_batch(b),
        )
        .unwrap();
        assert_eq!(w.finish().unwrap(), n as u64);
        paths
    };
    let parquet = write(HandoffKind::Parquet, "ranges.features.parquet");
    let raw = write(HandoffKind::Raw, "ranges.features.raw.json");
    let footer = footer_ranges(&parquet.handoff, &names);
    let desc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&raw.handoff).unwrap()).unwrap();
    // Through float32, as the worker reads both.
    let bound = |key: &str, j: usize| desc[key][j].as_f64().unwrap() as f32;
    for (j, name) in names.iter().enumerate() {
        let (lo, hi) = (bound("min", j), bound("max", j));
        let (flo, fhi) = footer[j];
        // Equal as numbers, which is how both sides compare them (-0.0 == +0.0) ...
        assert!(
            lo == flo && hi == fhi,
            "{name}: raw ({lo:e}, {hi:e}), footer ({flo:e}, {fhi:e})"
        );
        // ... and bit for bit apart from the sign of a zero, so a subnormal bound
        // reaches the worker unchanged on both sides.
        let bits = |v: f32| if v == 0.0 { 0 } else { v.to_bits() };
        assert_eq!((bits(lo), bits(hi)), (bits(flo), bits(fhi)), "{name}");
        assert_eq!(lo == hi, flo == fhi, "{name}: the constant-column decision");
    }
    // The corners are what they were built to be.
    assert!(footer[0].0 == footer[0].1 && footer[1].0 == footer[1].1);
    assert_eq!(footer[2].1.to_bits(), tiny.to_bits());
    assert_eq!(footer[3].0.to_bits(), (-f32::from_bits(3)).to_bits());
    assert!(footer[2].0 != footer[2].1 && footer[3].0 != footer[3].1);
}

#[test]
fn the_parquet_handoffs_row_groups_are_whole_until_the_last() {
    // The raw handoff's description tells the worker to sum its moments over groups of
    // `HANDOFF_ROW_GROUP_ROWS` rows, which is only the parquet handoff's partition if
    // the writer cuts full groups across the batches it is fed. It does: with groups
    // of 7 rows and batches of 5, the groups are 7, 7, 6.
    use arrow::datatypes::{DataType, Field, Schema};
    let path = scratch("rg_split.parquet");
    let schema = std::sync::Arc::new(Schema::new(vec![Field::new("x", DataType::Float32, false)]));
    let mut w =
        mumdia_io::table::BatchWriter::with_row_group_rows(&path, schema.clone(), 7).unwrap();
    for k in 0..4 {
        let v: Vec<f32> = (0..5).map(|i| (k * 5 + i) as f32).collect();
        w.write(
            &arrow::record_batch::RecordBatch::try_new(
                schema.clone(),
                vec![std::sync::Arc::new(arrow::array::Float32Array::from(v))],
            )
            .unwrap(),
        )
        .unwrap();
    }
    w.close().unwrap();
    assert_eq!(
        TableFile::open(&path).unwrap().row_group_rows(),
        vec![7, 7, 6]
    );
    // And the npy header is what numpy writes: padded to 64 bytes, newline-terminated.
    for (r, c) in [(0usize, 0usize), (12, 3), (258_753_296, 387)] {
        let h = npy_header(r, c);
        assert_eq!(h.len() % 64, 0);
        assert_eq!(*h.last().unwrap(), b'\n');
    }
}

/// The handoff exactly as it was written before the flat/bit metadata columns: the
/// three metadata columns as `Vec<String>`, `StringArray::from(Vec<String>)` for the
/// text arrays, `protein[start..end].to_vec()` for `Proteins`, and `label[i] ==
/// "decoy"` for `Label`. Kept verbatim in the test module so the shipped writer can be
/// pinned against THIS rather than against another copy of itself.
fn handoff_from_string_columns(
    paths: &SidecarPaths,
    names: &[String],
    meta: (&[String], &[String], &[String]),
    mz: &[f64],
    rows: &[Vec<f32>],
    block_rows: usize,
) {
    use arrow::array::{ArrayRef, Float32Array, Int32Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use std::io::Write as _;
    use std::sync::Arc;

    let (label, pform, protein) = meta;
    let nf = names.len();
    if paths.kind != HandoffKind::Parquet {
        let mut w = std::io::BufWriter::with_capacity(
            1 << 20,
            std::fs::File::create(&paths.handoff).unwrap(),
        );
        w.write_all(b"SpecId\tLabel\tScanNr\tExpMass\tCalcMass\t")
            .unwrap();
        w.write_all(names.join("\t").as_bytes()).unwrap();
        w.write_all(b"\tPeptide\tProteins\n").unwrap();
        for (i, values) in rows.iter().enumerate() {
            let lab = if label[i] == "decoy" { -1 } else { 1 };
            write!(w, "psm_{}\t{}\t{}\t{:.5}\t{:.5}\t", i, lab, i, mz[i], mz[i]).unwrap();
            for v in values.iter().take(nf) {
                write!(w, "{:.6}\t", v).unwrap();
            }
            writeln!(w, "-.{}.-\t{}", pform[i], protein[i]).unwrap();
        }
        w.flush().unwrap();
        return;
    }

    let mut fields: Vec<Field> = vec![
        Field::new("SpecId", DataType::Utf8, false),
        Field::new("Label", DataType::Int32, false),
        Field::new("ScanNr", DataType::Int32, false),
        Field::new("ExpMass", DataType::Float64, false),
        Field::new("CalcMass", DataType::Float64, false),
    ];
    for n in names {
        fields.push(Field::new(n, DataType::Float32, false));
    }
    fields.push(Field::new("Peptide", DataType::Utf8, false));
    fields.push(Field::new("Proteins", DataType::Utf8, false));
    let schema = Arc::new(Schema::new(fields));
    let mut w = mumdia_io::table::BatchWriter::with_row_group_rows(
        &paths.handoff,
        schema.clone(),
        HANDOFF_ROW_GROUP_ROWS,
    )
    .unwrap();
    let mut start = 0usize;
    while start < rows.len() {
        let end = (start + block_rows).min(rows.len());
        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(nf + 7);
        arrays.push(Arc::new(StringArray::from(
            (start..end).map(|i| format!("psm_{i}")).collect::<Vec<_>>(),
        )));
        arrays.push(Arc::new(Int32Array::from(
            (start..end)
                .map(|i| if label[i] == "decoy" { -1 } else { 1 })
                .collect::<Vec<_>>(),
        )));
        arrays.push(Arc::new(Int32Array::from(
            (start..end).map(|i| i as i32).collect::<Vec<_>>(),
        )));
        let mzv: Vec<f64> = mz[start..end].to_vec();
        arrays.push(Arc::new(Float64Array::from(mzv.clone())));
        arrays.push(Arc::new(Float64Array::from(mzv)));
        for fi in 0..nf {
            let col: Vec<f32> = rows[start..end].iter().map(|r| r[fi]).collect();
            arrays.push(Arc::new(Float32Array::from(col)));
        }
        arrays.push(Arc::new(StringArray::from(
            (start..end)
                .map(|i| format!("-.{}.-", pform[i]))
                .collect::<Vec<_>>(),
        )));
        arrays.push(Arc::new(StringArray::from(protein[start..end].to_vec())));
        w.write(&RecordBatch::try_new(schema.clone(), arrays).unwrap())
            .unwrap();
        start = end;
    }
    w.close().unwrap();
}

#[test]
fn the_flat_metadata_columns_write_the_same_handoff() {
    // The other half of the flat/bit output-equality claim, and the half the smoke run
    // cannot reach: `ci/smoke.sh` uses `configs/examples/native.json`, whose empty
    // `rescore` block leaves `classifier = native_tda` and `python = None`, so
    // `stream_to_handoff` is false and `run_pin_sidecar` is never entered. Every
    // rewritten read in `HandoffWriter` -- `is_decoy[i]` in the PIN row and in `Label`,
    // `pform.get(i)`/`protein.get(i)` in both encodings, and `from_iter_values` in
    // place of `StringArray::from(protein[start..end].to_vec())` -- is therefore
    // unexercised by the byte-identity evidence from a smoke run, and the streamed
    // -versus -matrix test above compares the new writer against itself.
    //
    // So: both encodings, a block boundary inside the data, decoys, and a protein
    // column with repeats (the `to_vec()` the flat path replaced).
    let names: Vec<String> = ["f0", "f1", "f2"].iter().map(|s| s.to_string()).collect();
    let n = 12usize;
    let label: Vec<String> = (0..n)
        .map(|i| if i % 3 == 0 { "decoy" } else { "target" }.to_string())
        .collect();
    let pform: Vec<String> = (0..n).map(|i| format!("PEPTIDEK[+16]/{i}")).collect();
    let protein: Vec<String> = (0..n)
        .map(|i| format!("sp|P{:05}|PROT_HUMAN;sp|Q{:05}|ALT", i % 5, i % 3))
        .collect();
    let mz: Vec<f64> = (0..n).map(|i| 400.0 + i as f64 * 1.5).collect();
    let values: Vec<Vec<f32>> = (0..n)
        .map(|i| {
            (0..names.len())
                .map(|j| (i * 7 + j) as f32 * 0.125 - 3.0)
                .collect()
        })
        .collect();
    let is_decoy: Vec<bool> = label.iter().map(|l| l == "decoy").collect();
    let fpform = StrCol::Flat(flat(&pform));
    let fprotein = StrCol::Flat(flat(&protein));

    for use_pq in [true, false] {
        let ext = if use_pq { "parquet" } else { "pin" };
        let old = SidecarPaths {
            handoff: scratch(&format!("hold.{ext}")),
            out: String::new(),
            foldkeys: String::new(),
            kind: HandoffKind::parquet_if(use_pq),
        };
        let new = SidecarPaths {
            handoff: scratch(&format!("hnew.{ext}")),
            out: String::new(),
            foldkeys: String::new(),
            kind: HandoffKind::parquet_if(use_pq),
        };
        handoff_from_string_columns(&old, &names, (&label, &pform, &protein), &mz, &values, 5);
        let meta = HandoffMeta::Pin {
            is_decoy: &is_decoy,
            pform: &fpform,
            protein: &fprotein,
            mz: &mz,
        };
        let mut w = HandoffWriter::new(&new, &names, meta)
            .unwrap()
            .with_block_rows(5);
        for (i, v) in values.iter().enumerate() {
            w.push_row(i, v).unwrap();
        }
        assert_eq!(w.finish().unwrap(), n as u64);
        assert_eq!(
            std::fs::read(&old.handoff).unwrap(),
            std::fs::read(&new.handoff).unwrap(),
            "the flat/bit handoff differs from the Vec<String> handoff (parquet = {use_pq})"
        );
    }
}

/// What the handoff block size costs, end to end, at the real column count.
///
/// Ignored: it stages and encodes several hundred MB. Run with
/// `cargo test -p mumdia --release handoff_block_size -- --ignored --nocapture`, and
/// run it three times: the numbers on [`HANDOFF_BATCH_ROWS`] are the minimum per arm
/// over three whole runs, and one run's arms do not separate from each other by more
/// than one arm varies between runs. It asserts nothing and it is not a regression
/// test; it is the only thing that can re-derive that constant.
///
/// Both arms pay for everything they use and nothing they do not: each builds its own
/// `HandoffWriter` with `new(..).with_block_rows(block)`, and the staging buffer is
/// reserved ONCE, at that arm's size, when the first block is staged; then it pushes
/// every row, transposes, builds every
/// `RecordBatch` and encodes to a real file. Nothing is hoisted out of the timer,
/// which is the point: the transpose is only part of the handoff write, so a
/// per-transpose speedup is not a per-stage speedup, and the second section below
/// shows exactly how much of the first is transpose.
#[test]
#[ignore]
fn handoff_block_size_end_to_end() {
    let nf = 387usize;
    let rows = 262_144usize;
    let names: Vec<String> = (0..nf).map(|j| format!("f{j}")).collect();
    let is_decoy: Vec<bool> = (0..rows).map(|i| i % 3 == 0).collect();
    let pform = StrCol::Flat(flat(
        &(0..rows)
            .map(|i| format!("PEPTIDEK[+16]{}", i % 100_000))
            .collect::<Vec<_>>(),
    ));
    let protein = StrCol::Flat(flat(
        &(0..rows)
            .map(|i| format!("sp|P{:05}|PROT_HUMAN", i % 70_000))
            .collect::<Vec<_>>(),
    ));
    let mz: Vec<f64> = (0..rows)
        .map(|i| 400.0 + (i % 9973) as f64 * 0.11)
        .collect();
    // 256 distinct rows, cycled: the values differ row to row, so snappy has real work
    // to do and the encode arm is not a degenerate one. Built once, outside every
    // timer, and read identically by every arm.
    let pool: Vec<Vec<f32>> = (0..256usize)
        .map(|k| {
            (0..nf)
                .map(|j| {
                    let x = (k * 2_654_435_761 + j * 40_503) as u32;
                    (x as f32 / u32::MAX as f32) * 1000.0 - 500.0
                })
                .collect()
        })
        .collect();

    for block in [250_000usize, 131_072, 65_536, 16_384, 4_096, 1_024] {
        let path = scratch(&format!("hbench_{block}.parquet"));
        let mut best = f64::INFINITY;
        let mut bytes = 0u64;
        // Min of three: this is a disk-touching benchmark on a shared machine, and one
        // arm being unlucky is otherwise indistinguishable from an effect.
        for _ in 0..3 {
            let paths = SidecarPaths {
                handoff: path.clone(),
                out: String::new(),
                foldkeys: String::new(),
                kind: HandoffKind::Parquet,
            };
            let t0 = std::time::Instant::now();
            let meta = HandoffMeta::Pin {
                is_decoy: &is_decoy,
                pform: &pform,
                protein: &protein,
                mz: &mz,
            };
            let mut w = HandoffWriter::new(&paths, &names, meta)
                .unwrap()
                .with_block_rows(block);
            for i in 0..rows {
                w.push_row(i, &pool[i % pool.len()]).unwrap();
            }
            assert_eq!(w.finish().unwrap(), rows as u64);
            best = best.min(t0.elapsed().as_secs_f64() * 1000.0);
            bytes = std::fs::metadata(&path).unwrap().len();
        }
        // `transient` is the staging buffer AND the columnar copy `flush_block`
        // gathers out of it: all `nf` column vectors are live until the
        // `RecordBatch` is built, so the block costs twice what it stages.
        println!(
            "block {block:>7}: {best:8.1} ms  ({:.2} s/Mrow)  transient {:>6.1} MB \
                 (stage {:.1} + columns {:.1})  file {:.1} MB",
            best / 1000.0 * 1e6 / rows as f64,
            (2 * block.min(rows) * nf * 4) as f64 / 1e6,
            (block.min(rows) * nf * 4) as f64 / 1e6,
            (block.min(rows) * nf * 4) as f64 / 1e6,
            bytes as f64 / 1e6
        );
        let _ = std::fs::remove_file(&path);
    }

    // The transpose ALONE, to locate the part the block size actually moves: stage a
    // block row-major, then gather each of the 387 columns out of it at a 1,548-byte
    // stride. Each arm allocates its own staging buffer and its own column vectors
    // inside its own timer, so neither is handed a buffer the other paid for.
    //
    // The gathered columns are COLLECTED AND HELD, exactly as `flush_block` holds them
    // in `arrays` until `RecordBatch::try_new`. An earlier version of this section read
    // only `col[0]` and dropped each column immediately, which is a different loop:
    // 386 of every 387 stores are then dead and formally removable, and the allocator
    // hands back the same hot buffer every iteration instead of `nf` distinct ones.
    println!("-- transpose only (no encode) --");
    for block in [250_000usize, 131_072, 16_384, 4_096, 1_024] {
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            let mut stage: Vec<f32> = Vec::with_capacity(block * nf);
            let mut done = 0usize;
            while done < rows {
                let k = block.min(rows - done);
                for i in 0..k {
                    stage.extend_from_slice(&pool[(done + i) % pool.len()]);
                }
                let mut cols: Vec<Vec<f32>> = Vec::with_capacity(nf);
                for fi in 0..nf {
                    cols.push((0..k).map(|r| stage[r * nf + fi]).collect());
                }
                std::hint::black_box(&cols);
                drop(cols);
                stage.clear();
                done += k;
            }
            best = best.min(t0.elapsed().as_secs_f64() * 1000.0);
        }
        println!(
            "block {block:>7}: {best:8.1} ms  ({:.2} s/Mrow)",
            best / 1000.0 * 1e6 / rows as f64
        );
    }
}

/// A minimal competed table: the metadata columns `rescore::run` reads plus two
/// feature columns. No `.schema.json` companion, so the feature list is reconstructed
/// from the parquet's own columns (`NON_FEATURE_COLUMNS`).
fn crafted_competed_table(path: &str, rows: usize) {
    crafted_competed_table_planting(path, rows, None, None);
}

/// The same table with one row's `label` replaced by a value that is neither
/// "target" nor "decoy".
fn crafted_competed_table_mislabelled(path: &str, rows: usize, row: usize, label: &str) {
    crafted_competed_table_inner(path, rows, None, None, Some((row, label)));
}

/// The same table with a NaN planted in the `feat_b` feature column and/or in the
/// `precursor_mz` metadata column, which is what a malformed competed input looks like
/// to the two validations (a null f64 cell reads back as NaN, so a null is the same
/// case).
fn crafted_competed_table_planting(
    path: &str,
    rows: usize,
    nan_feature_row: Option<usize>,
    nan_mz_row: Option<usize>,
) {
    crafted_competed_table_inner(path, rows, nan_feature_row, nan_mz_row, None);
}

fn crafted_competed_table_inner(
    path: &str,
    rows: usize,
    nan_feature_row: Option<usize>,
    nan_mz_row: Option<usize>,
    bad_label: Option<(usize, &str)>,
) {
    let cols = vec![
        Col::U32("candidate_id".into(), (0..rows as u32).collect()),
        Col::Str(
            "label".into(),
            (0..rows)
                .map(|i| match bad_label {
                    Some((row, l)) if row == i => l.to_string(),
                    _ => if i % 2 == 0 { "target" } else { "decoy" }.to_string(),
                })
                .collect(),
        ),
        Col::U32(
            "base_peptide_id".into(),
            (0..rows as u32).map(|i| i / 2).collect(),
        ),
        Col::Str(
            "peptidoform".into(),
            (0..rows).map(|i| format!("PEPTIDEK{i}")).collect(),
        ),
        Col::Str(
            "protein".into(),
            (0..rows).map(|i| format!("sp|P{i:04}|X")).collect(),
        ),
        Col::F64("charge".into(), (0..rows).map(|_| 2.0).collect()),
        Col::F64(
            "prelim_score".into(),
            (0..rows)
                .map(|i| if i % 2 == 0 { 9.0 } else { 1.0 } + i as f64 * 0.01)
                .collect(),
        ),
        Col::F64(
            "precursor_mz".into(),
            (0..rows)
                .map(|i| {
                    if nan_mz_row == Some(i) {
                        f64::NAN
                    } else {
                        400.0 + i as f64
                    }
                })
                .collect(),
        ),
        Col::F64(
            "apex_rt".into(),
            (0..rows).map(|i| 10.0 + i as f64).collect(),
        ),
        Col::F64(
            "elution_lo".into(),
            (0..rows).map(|i| 9.0 + i as f64).collect(),
        ),
        Col::F64(
            "elution_hi".into(),
            (0..rows).map(|i| 11.0 + i as f64).collect(),
        ),
        Col::I32("peak_rank".into(), vec![0; rows]),
        Col::F64(
            "feat_a".into(),
            (0..rows)
                .map(|i| if i % 2 == 0 { 3.0 } else { 0.5 })
                .collect(),
        ),
        Col::F64(
            "feat_b".into(),
            (0..rows)
                .map(|i| {
                    if nan_feature_row == Some(i) {
                        f64::NAN
                    } else {
                        (i % 7) as f64 * 0.25
                    }
                })
                .collect(),
        ),
    ];
    write_table(path, cols).unwrap();
}

/// Rows `lo..hi` of a larger crafted table, as a table of their own: the rows a band's
/// competed table holds when the pooled one is their concatenation.
fn crafted_rows(path: &str, lo: usize, hi: usize) {
    let r = lo..hi;
    let cols = vec![
        Col::U32("candidate_id".into(), r.clone().map(|i| i as u32).collect()),
        Col::Str(
            "label".into(),
            r.clone()
                .map(|i| if i % 3 == 0 { "decoy" } else { "target" }.to_string())
                .collect(),
        ),
        Col::U32(
            "base_peptide_id".into(),
            r.clone().map(|i| i as u32 / 2).collect(),
        ),
        Col::Str(
            "peptidoform".into(),
            r.clone().map(|i| format!("PEPTIDEK{}", i % 90)).collect(),
        ),
        Col::Str(
            "protein".into(),
            r.clone().map(|i| format!("sp|P{:04}|X", i % 40)).collect(),
        ),
        Col::F64(
            "charge".into(),
            r.clone().map(|i| 2.0 + (i % 2) as f64).collect(),
        ),
        Col::F64(
            "prelim_score".into(),
            r.clone().map(|i| ((i * 37) % 101) as f64 * 0.1).collect(),
        ),
        Col::F64(
            "precursor_mz".into(),
            r.clone().map(|i| 400.0 + i as f64).collect(),
        ),
        Col::F64(
            "apex_rt".into(),
            r.clone().map(|i| 10.0 + i as f64).collect(),
        ),
        Col::F64(
            "elution_lo".into(),
            r.clone().map(|i| 9.0 + i as f64).collect(),
        ),
        Col::F64(
            "elution_hi".into(),
            r.clone().map(|i| 11.0 + i as f64).collect(),
        ),
        Col::I32("peak_rank".into(), vec![0; hi - lo]),
        Col::F64(
            "feat_a".into(),
            r.clone()
                .map(|i| {
                    let noise = ((i * 7919) % 97) as f64 / 97.0;
                    if i % 3 == 0 {
                        noise
                    } else {
                        0.6 + noise
                    }
                })
                .collect(),
        ),
        Col::F64(
            "feat_b".into(),
            r.clone().map(|i| ((i * 31) % 17) as f64 * 0.25).collect(),
        ),
    ];
    write_table(path, cols).unwrap();
}

/// Rescore over a grouped run's band tables with a source map scores exactly what it
/// scores over the pooled tables they concatenate to (`groups.pool_competed = false`):
/// the same `psms_scored.parquet` bytes, for one run of three bands and for two runs.
#[test]
fn band_tables_with_a_source_map_score_the_pooled_tables_bytes() {
    let bands: Vec<String> = [(0, 110), (110, 260), (260, 420)]
        .iter()
        .enumerate()
        .map(|(k, &(lo, hi))| {
            let path = scratch(&format!("srcmap_band{k}.parquet"));
            crafted_rows(&path, lo, hi);
            path
        })
        .collect();
    let run_scored = |competed: &[String], sources: Option<&[u32]>, name: &str| {
        let out = scratch(&format!("srcmap_{name}_scored.parquet"));
        let cfg = RescoreConfig {
            classifier: RescorerKind::NativeTda,
            ..Default::default()
        };
        run(RescoreParams {
            competed,
            sources,
            out: &out,
            work_dir: &scratch(&format!("srcmap_{name}_work")),
            script_dir: "scripts",
            cfg: &cfg,
            config_hash: "test",
            shadow: None,
        })
        .unwrap();
        let report: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{out}.report.json")).unwrap())
                .unwrap();
        (std::fs::read(&out).unwrap(), report)
    };
    // One run: the pooled table is all 420 rows.
    let pooled = scratch("srcmap_pooled.parquet");
    crafted_rows(&pooled, 0, 420);
    let (want, want_report) = run_scored(std::slice::from_ref(&pooled), None, "one_pooled");
    let (got, got_report) = run_scored(&bands, Some(&[0, 0, 0]), "one_bands");
    assert!(
        got == want,
        "one run: the scored table differs from the pooled one's"
    );
    assert_eq!(want_report["params"]["classifier"], json!("native_tda"));
    assert!(want_report["params"].get("competed_sources").is_none());
    assert_eq!(got_report["params"]["competed_sources"], json!([0, 0, 0]));
    assert_eq!(
        got_report["stats"], want_report["stats"],
        "the counts at 1% are the pooled run's"
    );
    // Two runs: bands 0 and 1 are run 0, band 2 is run 1.
    let run0 = scratch("srcmap_run0.parquet");
    crafted_rows(&run0, 0, 260);
    let run1 = scratch("srcmap_run1.parquet");
    crafted_rows(&run1, 260, 420);
    let (want, _) = run_scored(&[run0, run1], None, "two_pooled");
    let (got, _) = run_scored(&bands, Some(&[0, 0, 1]), "two_bands");
    assert!(
        got == want,
        "two runs: the scored table differs from the pooled one's"
    );
    // A map of the wrong length, or one that goes back, is refused.
    let e = run(RescoreParams {
        competed: &bands,
        sources: Some(&[0, 1]),
        out: &scratch("srcmap_bad_scored.parquet"),
        work_dir: &scratch("srcmap_bad_work"),
        script_dir: "scripts",
        cfg: &RescoreConfig::default(),
        config_hash: "test",
        shadow: None,
    })
    .unwrap_err()
    .to_string();
    assert!(e.contains("2 sources for 3"), "{e}");
    let e = run(RescoreParams {
        competed: &bands,
        sources: Some(&[1, 0, 1]),
        out: &scratch("srcmap_bad2_scored.parquet"),
        work_dir: &scratch("srcmap_bad2_work"),
        script_dir: "scripts",
        cfg: &RescoreConfig::default(),
        config_hash: "test",
        shadow: None,
    })
    .unwrap_err()
    .to_string();
    assert!(e.contains("non-decreasing"), "{e}");
}

#[test]
fn too_few_decoys_rank_by_prelim_score_instead_of_training() {
    // 24 rows, 12 decoys, under the default min_train_decoys (100): the requested
    // sidecar is never needed (its interpreter does not exist), the rows are ranked by
    // prelim_score, and the report records that substitution
    let competed = scratch("fewdec_competed.parquet");
    crafted_competed_table(&competed, 24);
    let work = scratch("fewdec_work");
    let out = scratch("fewdec_scored.parquet");
    let cfg = RescoreConfig {
        classifier: RescorerKind::NnTorch,
        strict: true,
        python: Some("mumdia-no-such-interpreter-for-this-test".to_string()),
        ..Default::default()
    };
    run(RescoreParams {
        competed: &[competed],
        sources: None,
        out: &out,
        work_dir: &work,
        script_dir: "scripts",
        cfg: &cfg,
        config_hash: "test",
        shadow: None,
    })
    .unwrap();
    let rep: serde_json::Value = mumdia_io::json::read_json(&format!("{out}.report.json")).unwrap();
    assert_eq!(
        rep["params"]["classifier"],
        json!("prelim_score_few_decoys")
    );
    // A pool that is never handed to the sidecar leaves no handoff behind.
    no_handoff_rubble(&work);
}

/// The two row gathers of `run`, the prefilter cut and the top-K collapse, which no
/// other test reaches: every scored row keeps its own value in every column. The
/// crafted table derives each column from the candidate id, and the second table
/// repeats candidates 0 and 1 in the same run (`sources`), as promoted peaks do.
#[test]
fn the_prefilter_cut_and_the_top_k_collapse_keep_every_column_on_its_row() {
    let a = scratch("gathers_a.parquet");
    crafted_competed_table(&a, 600);
    let b = scratch("gathers_b.parquet");
    crafted_competed_table(&b, 2);
    let out = scratch("gathers_scored.parquet");
    let cfg = RescoreConfig {
        prefilter_min_psms: 0,
        prefilter_features: Some(vec!["feat_a".to_string()]),
        ..Default::default()
    };
    run(RescoreParams {
        competed: &[a, b],
        sources: Some(&[0, 0]),
        out: &out,
        work_dir: &scratch("gathers_work"),
        script_dir: "scripts",
        cfg: &cfg,
        config_hash: "test",
        shadow: None,
    })
    .unwrap();
    let t = TableFile::open(&out).unwrap();
    let cid = t.u32("candidate_id").unwrap();
    let label = t.str("label").unwrap();
    // The cut ran (ceil(301 x 0.35) = 106 of the 301 decoys), and the collapse left one
    // row per candidate, the repeated target 0 included.
    assert!(label.iter().filter(|l| *l == "decoy").count() <= 106);
    let mut ids = cid.clone();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), cid.len(), "one row per candidate");
    assert!(cid.contains(&0));
    let pform = t.str("peptidoform").unwrap();
    let protein = t.str("protein").unwrap();
    let base = t.u32("base_peptide_id").unwrap();
    let apex = t.f64("apex_rt").unwrap();
    let lo = t.f64("elution_lo").unwrap();
    let hi = t.f64("elution_hi").unwrap();
    let prelim = t.f64("prelim_score").unwrap();
    for (r, &c) in cid.iter().enumerate() {
        let i = c as usize;
        let want_label = ["target", "decoy"][i % 2];
        assert_eq!(label[r], want_label, "row {r}");
        assert_eq!(pform[r], format!("PEPTIDEK{i}"), "row {r}");
        assert_eq!(protein[r], format!("sp|P{i:04}|X"), "row {r}");
        assert_eq!(base[r], c / 2, "row {r}");
        let x = i as f64;
        assert_eq!(
            (apex[r], lo[r], hi[r]),
            (10.0 + x, 9.0 + x, 11.0 + x),
            "row {r}"
        );
        let want_prelim = [9.0, 1.0][i % 2] + x * 0.01;
        assert_eq!(prelim[r], want_prelim, "row {r}");
    }
}

#[test]
fn strict_sidecar_streams_the_handoff_without_building_a_matrix() {
    // End-to-end through `run`: under strict with a PIN sidecar the features go from
    // the competed parquet straight into the handoff, and no `FeatureMatrix` is
    // allocated. Driven with a worker that runs and writes no scores, so the run fails
    // without needing a Python environment -- but only AFTER the handoff has been
    // written from the streamed features, which is what is asserted. Both handoffs: the
    // default `raw` and `parquet`.
    //
    // The "interpreter" is this test binary: it reads the worker's arguments as test
    // filters, runs nothing and exits 0. A worker that ran leaves its input behind for
    // a look at it; one that could not be started no longer does (second loop).
    use mumdia_core::config::Handoff;
    assert_eq!(
        RescoreConfig::default().handoff,
        Handoff::Raw,
        "the default handoff"
    );
    for handoff in [Handoff::Raw, Handoff::Parquet] {
        let tag = format!("{handoff:?}").to_lowercase();
        let competed = scratch(&format!("run_{tag}_competed.parquet"));
        crafted_competed_table(&competed, 24);
        let work = scratch(&format!("run_{tag}_work"));
        let out = scratch(&format!("run_{tag}_scored.parquet"));
        let cfg = RescoreConfig {
            classifier: RescorerKind::NnTorch,
            strict: true,
            python: Some(
                std::env::current_exe()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned(),
            ),
            handoff,
            // 12 decoys: this test is about the sidecar path, so the few-decoy
            // fallback (`min_train_decoys`) is off
            min_train_decoys: 0,
            ..Default::default()
        };
        let err = run(RescoreParams {
            competed: &[competed],
            sources: None,
            out: &out,
            work_dir: &work,
            script_dir: "scripts",
            cfg: &cfg,
            config_hash: "test",
            shadow: None,
        })
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("NnTorch sidecar failed") && err.contains("strict"),
            "{tag}: {err}"
        );
        // The handoff is named per invocation and holds every row exactly once in flat
        // order with the PIN column contract.
        let handoffs = handoffs_in(&work, &out);
        assert_eq!(handoffs.len(), 1, "{tag}: {handoffs:?}");
        let labels: Vec<i32> = (0..24).map(|i| if i % 2 == 0 { 1 } else { -1 }).collect();
        let feat_a: Vec<f32> = (0..24)
            .map(|i| if i % 2 == 0 { 3.0f32 } else { 0.5 })
            .collect();
        match handoff {
            Handoff::Parquet => {
                assert!(handoffs[0].ends_with(".features.parquet"), "{handoffs:?}");
                let meta = mumdia_io::table::Table::read(&handoffs[0]).unwrap();
                let got_a = meta.f32("feat_a").unwrap();
                assert_eq!(meta.nrows, 24, "{tag}");
                assert_eq!(
                    meta.i32("ScanNr").unwrap(),
                    (0..24).collect::<Vec<i32>>(),
                    "{tag}"
                );
                assert_eq!(meta.i32("Label").unwrap(), labels, "{tag}");
                assert_eq!(got_a, feat_a, "{tag}");
            }
            _ => {
                // RawHandoff v2: description, matrix, 2-col `[Label: Int8, fold_key: UInt32]`,
                // and no separate `.foldkeys.parquet` file.
                assert!(handoffs[0].ends_with(".features.raw.json"), "{handoffs:?}");
                let desc: serde_json::Value = mumdia_io::json::read_json(&handoffs[0]).unwrap();
                assert_eq!(desc["version"], 2, "{tag}");
                assert_eq!(desc["dropped_constant_cols"], json!(["charge"]), "{tag}");
                assert_eq!(desc["rows"], 24);
                let names: Vec<String> = serde_json::from_value(desc["features"].clone()).unwrap();
                assert!(!names.iter().any(|n| n == "charge"), "{tag}: {names:?}");
                let dir = std::path::Path::new(&handoffs[0]).parent().unwrap();
                let file = |key: &str| {
                    dir.join(desc[key].as_str().unwrap())
                        .to_string_lossy()
                        .into_owned()
                };
                let (rows, cols, values) = read_npy_f32(&file("features_file"));
                assert_eq!((rows, cols), (24, names.len()));
                let k = names.iter().position(|n| n == "feat_a").unwrap();
                let got_a: Vec<f32> = (0..rows).map(|r| values[r * cols + k]).collect();
                assert_eq!(got_a, feat_a, "{tag}");
                let (got_labels, got_keys) = read_raw_meta_v2(&file("metadata_file"));
                let want_labels: Vec<i8> = labels.iter().map(|&l| l as i8).collect();
                let want_keys: Vec<u32> = (0..24u32).map(|i| i / 2).collect();
                assert_eq!(got_labels, want_labels, "{tag}: Label");
                assert_eq!(got_keys, want_keys, "{tag}: fold_key");
                let fk_left: Vec<String> = std::fs::read_dir(&work)
                    .unwrap()
                    .filter_map(|e| e.ok())
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .filter(|n| n.ends_with(".foldkeys.parquet"))
                    .collect();
                assert!(
                    fk_left.is_empty(),
                    "{tag}: unexpected foldkeys: {fk_left:?}"
                );
            }
        }
    }
    // A worker that cannot be started reads nothing: the complete handoff it was written
    // for is removed with the failure instead of staying in the work directory.
    for handoff in [Handoff::Raw, Handoff::Parquet, Handoff::Tsv] {
        let tag = format!("nospawn_{handoff:?}").to_lowercase();
        let competed = scratch(&format!("run_{tag}_competed.parquet"));
        crafted_competed_table(&competed, 24);
        let work = scratch(&format!("run_{tag}_work"));
        let out = scratch(&format!("run_{tag}_scored.parquet"));
        let cfg = RescoreConfig {
            classifier: RescorerKind::NnTorch,
            strict: true,
            python: Some("mumdia-no-such-interpreter-for-this-test".to_string()),
            handoff,
            min_train_decoys: 0,
            ..Default::default()
        };
        let err = run(RescoreParams {
            competed: &[competed],
            sources: None,
            out: &out,
            work_dir: &work,
            script_dir: "scripts",
            cfg: &cfg,
            config_hash: "test",
            shadow: None,
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("spawning sidecar failed"), "{tag}: {err}");
        no_handoff_rubble(&work);
    }
}

#[test]
fn the_handoff_guard_removes_unread_files_and_keeps_those_of_a_worker_that_ran() {
    let paths = |tag: &str| SidecarPaths {
        handoff: scratch(&format!("guard_{tag}.features.raw.json")),
        out: scratch(&format!("guard_{tag}_out.parquet")),
        foldkeys: scratch(&format!("guard_{tag}.foldkeys.parquet")),
        kind: HandoffKind::Raw,
    };
    let write = |p: &SidecarPaths| {
        for f in p.files() {
            std::fs::write(f, b"handoff").unwrap();
        }
    };
    let left = |p: &SidecarPaths| {
        p.files()
            .iter()
            .filter(|f| std::path::Path::new(f).exists())
            .count()
    };
    // Dropped before the worker ran (an early return): nothing is left.
    let unread = paths("unread");
    write(&unread);
    drop(HandoffGuard::new(&unread));
    assert_eq!(left(&unread), 0);
    // The worker ran: the guard stands down and the files are the caller's to decide.
    let ran = paths("ran");
    write(&ran);
    let mut guard = HandoffGuard::new(&ran);
    guard.keep();
    drop(guard);
    assert_eq!(left(&ran), 5);
    ran.discard();
}

#[test]
fn the_uniqueness_check_does_not_size_its_bitset_by_a_stray_id() {
    // An id far above any library takes the set, not 512 MiB of bitset, and decides
    // the same thing.
    let big = u32::MAX;
    assert!(every_candidate_is_unique(&[0, 0, 1, 1], &[5, big, 5, big]));
    assert!(!every_candidate_is_unique(&[0, 0, 0], &[big, 7, big]));
    assert!(!every_candidate_is_unique(&[0, 0, 1, 1], &[5, big, 6, 6]));
    assert!(every_candidate_is_unique(&[0], &[UNIQUE_BITSET_MAX_ID + 1]));
    assert!(every_candidate_is_unique(
        &[0, 0],
        &[UNIQUE_BITSET_MAX_ID, 0]
    ));
    assert!(!every_candidate_is_unique(&[1, 0], &[big, 4]));
}

#[test]
fn a_pin_field_cannot_split_its_row() {
    use crate::protein_annotations::tsv_safe;
    assert_eq!(tsv_safe("sp|P1|X"), "sp|P1|X");
    assert!(matches!(
        tsv_safe("PEPTIDEK"),
        std::borrow::Cow::Borrowed(_)
    ));
    assert_eq!(tsv_safe("sp|P1|X\ta\r\nb"), "sp|P1|X a  b");
}

/// Drive `run` down the streamed-handoff path (strict + a sidecar classifier + an
/// interpreter that cannot be spawned) and return the error, the handoff path the
/// invocation used, and its work directory.
fn run_streamed(competed: &str, name: &str) -> (String, String, String) {
    run_streamed_with(competed, name, RescoreConfig::default().handoff)
}

/// [`run_streamed`] with the handoff named.
fn run_streamed_with(
    competed: &str,
    name: &str,
    handoff: mumdia_core::config::Handoff,
) -> (String, String, String) {
    let work = scratch(&format!("{name}_work"));
    let out = scratch(&format!("{name}_scored.parquet"));
    let cfg = RescoreConfig {
        classifier: RescorerKind::NnTorch,
        strict: true,
        python: Some("mumdia-no-such-interpreter-for-this-test".to_string()),
        handoff,
        ..Default::default()
    };
    let err = run(RescoreParams {
        competed: &[competed.to_string()],
        sources: None,
        out: &out,
        work_dir: &work,
        script_dir: "scripts",
        cfg: &cfg,
        config_hash: "test",
        shadow: None,
    })
    .unwrap_err()
    .to_string();
    // The handoff this invocation left, if it left one; otherwise a name under its
    // prefix that no file has, for the callers' `exists` checks.
    let handoff = handoffs_in(&work, &out)
        .into_iter()
        .next()
        .unwrap_or_else(|| {
            format!(
                "{work}/rescore_{}_none.features.parquet",
                std::process::id()
            )
        });
    (err, handoff, work)
}

/// Whether a file name is a handoff's: the parquet table, the raw description, matrix or
/// metadata, or the PIN.
fn is_handoff_file(name: &str) -> bool {
    [
        ".features.parquet",
        ".features.raw.json",
        ".features.f32.npy",
        ".features.meta.parquet",
        ".pin",
    ]
    .iter()
    .any(|ext| name.ends_with(ext))
}

/// The handoffs in `work` named after `out` by this process: the parquet table or the
/// raw description (`rescore_<out stem>_<PID>_<nonce>.features.parquet` or
/// `.features.raw.json`), one per invocation.
fn handoffs_in(work: &str, out: &str) -> Vec<String> {
    let prefix = format!(
        "rescore_{}_{}_",
        std::path::Path::new(out)
            .file_stem()
            .unwrap()
            .to_str()
            .unwrap(),
        std::process::id()
    );
    let mut found: Vec<String> = std::fs::read_dir(work)
        .map(|d| {
            d.filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().to_string())
                .filter(|n| {
                    n.starts_with(&prefix)
                        && (n.ends_with(".features.parquet") || n.ends_with(".features.raw.json"))
                })
                .map(|n| format!("{work}/{n}"))
                .collect()
        })
        .unwrap_or_default();
    found.sort();
    found
}

/// Nothing that looks like a handoff (published or half-written) is left in `work`.
fn no_handoff_rubble(work: &str) {
    let left: Vec<String> = std::fs::read_dir(work)
        .map(|d| {
            d.filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().to_string())
                .filter(|n| is_handoff_file(n))
                .collect()
        })
        .unwrap_or_default();
    assert!(left.is_empty(), "handoff rubble left behind: {left:?}");
}

#[test]
fn a_non_finite_feature_aborts_the_stream_instead_of_writing_the_whole_handoff() {
    // Before the features were streamed, the non-finite scan ran over the resident
    // matrix and bailed before `run_pin_sidecar` was ever entered, so a malformed
    // competed table cost nothing. Streaming moved the scan into the write and then
    // reported it after `finish()`: the full handoff -- hundreds of GB at experiment
    // scale -- was written and published for a run that was always going to abort.
    // The row and column named must not change, and the file must not be there.
    use mumdia_core::config::Handoff;
    for handoff in [Handoff::Raw, Handoff::Parquet] {
        let tag = format!("nanfeat_{handoff:?}").to_lowercase();
        let competed = scratch(&format!("{tag}_competed.parquet"));
        crafted_competed_table_planting(&competed, 24, Some(3), None);
        let (err, handoff, work) = run_streamed_with(&competed, &tag, handoff);
        assert_eq!(
            err, "rescore input contains non-finite feature 'feat_b' at flat row 3: NaN",
            "the message must name the same row and column the serial scan named"
        );
        assert!(
            !std::path::Path::new(&handoff).exists(),
            "the handoff must not survive a stream that aborted: {handoff}"
        );
        no_handoff_rubble(&work);
    }
}

#[test]
fn a_non_finite_precursor_mz_aborts_the_stream_at_its_row() {
    // The scalar scan runs before the stream, so its row is already known; the stream
    // still has to reach that row before the message is decided (an earlier bad feature
    // would win), and must stop there rather than write the remaining rows.
    use mumdia_core::config::Handoff;
    for handoff in [Handoff::Raw, Handoff::Parquet] {
        let tag = format!("nanmz_{handoff:?}").to_lowercase();
        let competed = scratch(&format!("{tag}_competed.parquet"));
        crafted_competed_table_planting(&competed, 24, None, Some(2));
        let (err, handoff, work) = run_streamed_with(&competed, &tag, handoff);
        assert_eq!(
            err,
            "rescore input contains non-finite prelim_score/precursor_mz at flat row 2"
        );
        assert!(!std::path::Path::new(&handoff).exists(), "{handoff}");
        no_handoff_rubble(&work);
    }
}

#[test]
fn the_first_offending_row_still_decides_the_message_when_both_kinds_are_present() {
    // The serial loop this replaces checked a row's features before its scalars and
    // stopped at the first offending ROW. Aborting the stream early must not change
    // which of the two answers is reported.
    let a = scratch("both_scalar_first.parquet");
    crafted_competed_table_planting(&a, 24, Some(5), Some(2));
    let (err, _, _) = run_streamed(&a, "both_scalar_first");
    assert_eq!(
        err, "rescore input contains non-finite prelim_score/precursor_mz at flat row 2",
        "the scalar row is earlier, so it is the one reported"
    );

    let b = scratch("both_feature_first.parquet");
    crafted_competed_table_planting(&b, 24, Some(1), Some(4));
    let (err, _, _) = run_streamed(&b, "both_feature_first");
    assert_eq!(
        err, "rescore input contains non-finite feature 'feat_b' at flat row 1: NaN",
        "the feature row is earlier, so it is the one reported"
    );
}

#[test]
fn the_earlier_row_wins_and_a_tie_goes_to_the_feature() {
    // The tie-break `bail_non_finite` applies, pinned directly: within one row the old
    // serial loop tested the features first, so an equal row index reports the feature.
    let names: Vec<String> = ["f0", "f1"].iter().map(|s| s.to_string()).collect();
    assert!(bail_non_finite(None, None, &names).is_ok());
    let feature_at = |row: usize| Some((row, 1, f32::NAN));
    for (feature, scalar, expect) in [
        (feature_at(3), None, "feature 'f1' at flat row 3"),
        (None, Some(3), "prelim_score/precursor_mz at flat row 3"),
        (feature_at(3), Some(7), "feature 'f1' at flat row 3"),
        (
            feature_at(7),
            Some(3),
            "prelim_score/precursor_mz at flat row 3",
        ),
        (feature_at(3), Some(3), "feature 'f1' at flat row 3"),
    ] {
        let err = bail_non_finite(feature, scalar, &names)
            .unwrap_err()
            .to_string();
        assert!(err.contains(expect), "{err} should contain {expect}");
    }
}

#[test]
fn an_unknown_label_is_still_refused_by_its_value() {
    // `label` is no longer carried as a `Vec<String>`, so the check that used to be
    // `fdr::validate_labels(&label)` now runs on the flat text during the read. The
    // behaviour it has to keep is the OLD one, in both halves: an unknown value is a
    // hard error, and the message names the value it saw -- a bool could not. It also
    // has to fail at the same point, before a byte of handoff is written.
    let competed = scratch("badlabel_competed.parquet");
    crafted_competed_table_mislabelled(&competed, 24, 7, "TARGET");
    let (err, handoff, work) = run_streamed(&competed, "badlabel");
    assert!(
        err.contains(r#"unknown PSM label "TARGET""#)
            && err.contains(r#"expected "target" or "decoy""#),
        "{err}"
    );
    assert!(!std::path::Path::new(&handoff).exists(), "{handoff}");
    no_handoff_rubble(&work);

    // An empty label is refused the same way, and is not silently a target.
    let competed = scratch("emptylabel_competed.parquet");
    crafted_competed_table_mislabelled(&competed, 24, 0, "");
    let (err, _, _) = run_streamed(&competed, "emptylabel");
    assert!(err.contains(r#"unknown PSM label """#), "{err}");
}

#[test]
fn a_feature_schema_with_no_feature_columns_is_refused() {
    // Reachable only through a hand-written companion: an explicitly empty
    // `rescore.features` list is already refused, and `FeatureSchema::read` refuses to
    // reconstruct an empty list from the parquet. What the old validation did with it
    // was an accident of `chunks_exact(n_features.max(1))` over an empty buffer: the
    // loop ran zero times, which ALSO skipped the prelim_score/precursor_mz check for
    // every row, and the run went on to train on no features at all.
    let competed = scratch("nofeat_competed.parquet");
    crafted_competed_table(&competed, 8);
    std::fs::write(
        format!("{competed}.schema.json"),
        r#"{"feature_columns":[],"schema_id":"empty-for-this-test"}"#,
    )
    .unwrap();
    let (err, _, work) = run_streamed(&competed, "nofeat");
    std::fs::remove_file(format!("{competed}.schema.json")).ok();
    assert!(
        err.contains("declares no feature columns"),
        "an empty feature set must be refused by name: {err}"
    );
    no_handoff_rubble(&work);
}

#[test]
fn a_pass_that_disagrees_about_the_row_count_is_refused_with_both_counts() {
    assert!(refuse_row_disagreement("the streamed handoff", 10, 10).is_ok());
    let err = refuse_row_disagreement("the feature matrix", 9, 10)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("the feature matrix has 9 rows where 10 were expected"),
        "{err}"
    );
    assert!(err.contains("row-misaligns"), "{err}");
}

#[test]
fn a_shared_column_array_writes_the_same_parquet_as_two_copies() {
    use arrow::array::{ArrayRef, Int32Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use std::sync::Arc;

    // `write_scored_table` hands the same Arrow array to `protein`/`protein_group` and
    // to the three aliases of the pooled q. This asserts the file that produces is
    // byte-for-byte the file `write_table` produced from separate, equal vectors --
    // the output-equality claim of that change, on the mechanism it rests on.
    //
    // The row count is what makes the comparison capable of failing. `write_table`
    // encodes in 65,536-row chunks and `write_scored_table` writes one batch, so below
    // 65,536 rows both write exactly one chunk and no arrangement of the data could
    // tell them apart -- the test asserted the new shape at a size where the two
    // writers cannot diverge. Chunking is not free of that risk in general: mumdia-io's
    // `an_entirely_null_column_keeps_its_rows_but_not_its_page_framing` shows a column
    // type whose page framing DOES move at a chunk boundary. 3 chunks and a short last
    // one is the shape that can catch it here, on the scored table's own duplicate-array
    // arrangement and with a string column in it. The writer's 1,048,576-row row-group
    // seam is the other place the two could part; mumdia-io pins that one directly, at
    // 1,048,583 rows, in `the_row_groups_fall_in_the_same_places_past_the_row_group_maximum`.
    let n = 3 * (1usize << 16) + 7;
    let dir = std::env::temp_dir().join("mumdia_scored_share_test");
    std::fs::create_dir_all(&dir).unwrap();
    let pid = std::process::id();
    let a = dir.join(format!("copies_{pid}.parquet"));
    let b = dir.join(format!("shared_{pid}.parquet"));
    let prot: Vec<String> = (0..n)
        .map(|i| format!("sp|P{:05}|PROT_HUMAN", i % 700))
        .collect();
    let q: Vec<f64> = (0..n).map(|i| (i % 97) as f64 / 97.0).collect();
    let rank: Vec<i32> = (0..n).map(|i| (i % 3) as i32).collect();
    write_table(
        a.to_str().unwrap(),
        vec![
            Col::Str("protein".into(), prot.clone()),
            Col::F64("q_value".into(), q.clone()),
            Col::Str("protein_group".into(), prot.clone()),
            Col::F64("global_q_value".into(), q.clone()),
            Col::I32("selected_peak_rank".into(), rank.clone()),
        ],
    )
    .unwrap();

    let schema = Arc::new(Schema::new(vec![
        Field::new("protein", DataType::Utf8, false),
        Field::new("q_value", DataType::Float64, false),
        Field::new("protein_group", DataType::Utf8, false),
        Field::new("global_q_value", DataType::Float64, false),
        Field::new("selected_peak_rank", DataType::Int32, false),
    ]));
    let protein: ArrayRef = Arc::new(StringArray::from(prot));
    let qq: ArrayRef = Arc::new(Float64Array::from(q));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            protein.clone(),
            qq.clone(),
            protein,
            qq,
            Arc::new(Int32Array::from(rank)),
        ],
    )
    .unwrap();
    let mut w = mumdia_io::table::BatchWriter::new(b.to_str().unwrap(), schema).unwrap();
    w.write(&batch).unwrap();
    assert_eq!(w.close().unwrap(), n as u64);
    assert_eq!(
        std::fs::read(&a).unwrap(),
        std::fs::read(&b).unwrap(),
        "sharing one array across duplicate columns must not change the parquet"
    );
}

#[test]
fn a_one_sided_population_is_refused_with_both_counts_named() {
    assert!(require_both_labels(10, 5).is_ok());
    for (t, d) in [(10usize, 0usize), (0, 10), (0, 0)] {
        let err = require_both_labels(t, d).unwrap_err().to_string();
        // Which side is missing points at a different cause, so both counts
        // have to appear in the message.
        assert!(err.contains(&format!("targets={t}")), "{err}");
        assert!(err.contains(&format!("decoys={d}")), "{err}");
        assert!(err.contains("valid FDR"), "{err}");
    }
}

#[test]
fn competed_feature_schema_must_match_id_and_ordered_columns() {
    let expected = FeatureSchema {
        feature_columns: vec!["a".into(), "b".into()],
        schema_id: "schema-a".into(),
    };
    let same = FeatureSchema {
        feature_columns: vec!["a".into(), "b".into()],
        schema_id: "schema-a".into(),
    };
    assert!(validate_feature_schema(&expected, &same, "same.parquet").is_ok());

    let reordered = FeatureSchema {
        feature_columns: vec!["b".into(), "a".into()],
        schema_id: "schema-a".into(),
    };
    assert!(validate_feature_schema(&expected, &reordered, "reordered.parquet").is_err());

    let different_id = FeatureSchema {
        feature_columns: vec!["a".into(), "b".into()],
        schema_id: "schema-b".into(),
    };
    assert!(validate_feature_schema(&expected, &different_id, "id.parquet").is_err());
}

/// A pool mixing runs scored with and without the ion-mobility family is refused by the
/// one schema check, with a message that names the family, in either order.
#[test]
fn a_mixed_3d_4d_pool_names_the_ion_mobility_family() {
    use crate::stages::features::{active_features, feature_schema_id};
    use mumdia_core::config::FeatureSet;
    let schema = |im: bool| {
        let cols = active_features(FeatureSet::Extended, im);
        FeatureSchema {
            schema_id: feature_schema_id(&cols),
            feature_columns: cols,
        }
    };
    let (flat, mobile) = (schema(false), schema(true));
    assert_ne!(flat.schema_id, mobile.schema_id);
    for (a, b) in [(&flat, &mobile), (&mobile, &flat)] {
        let err = validate_feature_schema(a, b, "run2.parquet")
            .unwrap_err()
            .to_string();
        assert!(err.contains("ion-mobility feature family"), "{err}");
        assert!(err.contains("features.im_features"), "{err}");
    }
    assert!(validate_feature_schema(&mobile, &schema(true), "same.parquet").is_ok());
}

/// `run_psm_q` exactly as `run` computed it before `per_source_q`: one index vector per
/// source, the pair form of the kernel.
fn per_source_q_reference(
    source: &[u32],
    scores: &[f64],
    is_decoy: &[bool],
    is_entrapment: &[bool],
    is_real: &[bool],
    qmode: QMode,
    ratio: f64,
) -> Vec<f64> {
    let mut by_src: std::collections::BTreeMap<u32, Vec<usize>> = std::collections::BTreeMap::new();
    for (i, &s) in source.iter().enumerate() {
        by_src.entry(s).or_default().push(i);
    }
    let mut rq = vec![1.0f64; scores.len()];
    for (_s, idxs) in by_src {
        let q = match qmode {
            QMode::Decoy => {
                let sd: Vec<(f64, bool)> = idxs.iter().map(|&i| (scores[i], is_decoy[i])).collect();
                target_decoy_q(&sd)
            }
            QMode::Entrapment => {
                let sc: Vec<f64> = idxs.iter().map(|&i| scores[i]).collect();
                let en: Vec<bool> = idxs.iter().map(|&i| is_entrapment[i]).collect();
                let re: Vec<bool> = idxs.iter().map(|&i| is_real[i]).collect();
                entrapment_q(&sc, &en, &re, ratio)
            }
        };
        for (k, &i) in idxs.iter().enumerate() {
            rq[i] = q[k];
        }
    }
    rq
}

#[test]
fn per_source_q_reproduces_the_index_vector_form() {
    // Contiguous sources (the stage's own layout) and one source; ties in the scores;
    // both nulls.
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let n = 3_000usize;
    let scores: Vec<f64> = (0..n).map(|_| (next() % 400) as f64 * 0.25).collect();
    let is_decoy: Vec<bool> = (0..n).map(|_| next() % 3 == 0).collect();
    let is_ent: Vec<bool> = (0..n).map(|i| !is_decoy[i] && next() % 7 == 0).collect();
    let is_real: Vec<bool> = (0..n).map(|i| !is_decoy[i] && !is_ent[i]).collect();
    let contiguous: Vec<u32> = (0..n).map(|i| (i * 4 / n) as u32).collect();
    let single = vec![0u32; n];
    for qmode in [QMode::Decoy, QMode::Entrapment] {
        let pooled = match qmode {
            QMode::Decoy => {
                let sd: Vec<(f64, bool)> = scores
                    .iter()
                    .copied()
                    .zip(is_decoy.iter().copied())
                    .collect();
                target_decoy_q(&sd)
            }
            QMode::Entrapment => entrapment_q(&scores, &is_ent, &is_real, 1.5),
        };
        // The split form of the pooled q is the pair form.
        if qmode == QMode::Decoy {
            assert_eq!(target_decoy_q_split(&scores, &is_decoy), pooled);
        }
        for source in [&contiguous, &single] {
            let want =
                per_source_q_reference(source, &scores, &is_decoy, &is_ent, &is_real, qmode, 1.5);
            let got = per_source_q(
                source, &scores, &is_decoy, &is_ent, &is_real, qmode, 1.5, &pooled,
            );
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn the_sidecar_files_are_removed_unless_kept() {
    let files: Vec<String> = ["h.parquet", "k.parquet", "o.parquet"]
        .iter()
        .map(|n| scratch(&format!("cleanup_{n}")))
        .collect();
    let refs: Vec<&str> = files.iter().map(String::as_str).collect();
    for f in &files {
        std::fs::write(f, b"12345").unwrap();
    }
    // Kept: nothing removed, nothing counted.
    assert_eq!(remove_sidecar_files(&refs, true), 0);
    assert!(files.iter().all(|f| std::path::Path::new(f).exists()));
    // Removed, and a file that is already gone is not an error.
    std::fs::remove_file(&files[1]).unwrap();
    assert_eq!(remove_sidecar_files(&refs, false), 10);
    assert!(files.iter().all(|f| !std::path::Path::new(f).exists()));
    // The flag's spellings.
    for (v, want) in [
        (None, false),
        (Some("1"), true),
        (Some(" TRUE "), true),
        (Some("yes"), true),
        (Some("on"), true),
        (Some("0"), false),
        (Some(""), false),
        (Some("no"), false),
    ] {
        assert_eq!(env_flag(v), want, "{v:?}");
    }
}

#[test]
fn the_space_check_refuses_below_the_floor_and_names_the_way_out() {
    // A parquet file has no floor: the check only warns about it.
    let pq = handoff_space(1_000, 100, HandoffFormat::Parquet, 0);
    assert_eq!(pq.floor, 0);
    assert_eq!(pq.estimate, 1_000 * 100 * 4 + 1_000 * 72);
    // The PIN and the raw matrix have one, from their uncompressed bytes.
    let pin = handoff_space(1_000, 100, HandoffFormat::Pin, 0);
    assert_eq!(pin.floor, 1_000 * 100 * 9 + 1_000 * 32);
    let raw = handoff_space(1_000, 100, HandoffFormat::Raw, 0);
    assert_eq!(raw.floor, 1_000 * 100 * 4 + 64);
    // The memmap is in the estimate, not the floor.
    let with_mm = handoff_space(1_000, 100, HandoffFormat::Raw, 400_000);
    assert_eq!(with_mm.floor, raw.floor);
    assert_eq!(with_mm.estimate, raw.estimate + 400_000);
    assert_eq!(with_mm.memmap, 400_000);

    let e = space_verdict(pin.floor - 1, pin, "D:/x", 1_000, 100, HandoffFormat::Pin)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("MUMDIA_SIDECAR_DIR") && e.contains("--work-dir"),
        "{e}"
    );
    assert!(
        e.contains("D:/x") && e.contains("1000 PSMs x 100 features"),
        "{e}"
    );
    // Between the floor and the estimate it warns and goes on; above it, silently.
    space_verdict(pin.floor, pin, "D:/x", 1_000, 100, HandoffFormat::Pin).unwrap();
    space_verdict(pin.estimate, pin, "D:/x", 1_000, 100, HandoffFormat::Pin).unwrap();
    // A parquet handoff is never refused, however little room there is.
    space_verdict(0, pq, "D:/x", 1_000, 100, HandoffFormat::Parquet).unwrap();
    // A directory whose volume cannot be named skips the check.
    assert_eq!(crate::storage::free_space(std::path::Path::new("")), None);
}

#[test]
fn the_space_floor_is_never_above_what_the_handoff_writes() {
    // The floor refuses a run, so it must be a true minimum of the bytes written. The
    // smallest rows there are: every value 0, empty peptide and protein, the first row
    // indices. The PIN and the raw matrix must reach their floors; a parquet handoff of
    // such rows is far below the half of the raw size the floor used to assume.
    let (n, nf) = (2_000usize, 50usize);
    let names: Vec<String> = (0..nf).map(|j| format!("f{j}")).collect();
    let is_decoy = vec![false; n];
    let empty = StrCol::Flat(flat(&vec![""; n]));
    let mz = vec![0.0f64; n];
    let fold_key = vec![0u32; n];
    let row = vec![0.0f32; nf];
    let write = |kind: HandoffKind, name: &str| -> u64 {
        let paths = SidecarPaths {
            handoff: scratch(name),
            out: String::new(),
            foldkeys: String::new(),
            kind,
        };
        let meta = if kind == HandoffKind::Raw {
            HandoffMeta::Raw {
                is_decoy: &is_decoy,
                fold_key: &fold_key,
                dropped_constant_cols: &[],
            }
        } else {
            HandoffMeta::Pin {
                is_decoy: &is_decoy,
                pform: &empty,
                protein: &empty,
                mz: &mz,
            }
        };
        let mut w = HandoffWriter::new(&paths, &names, meta).unwrap();
        for i in 0..n {
            w.push_row(i, &row).unwrap();
        }
        w.finish().unwrap();
        match paths.raw_files() {
            Some((matrix, _)) => std::fs::metadata(matrix).unwrap().len(),
            None => std::fs::metadata(&paths.handoff).unwrap().len(),
        }
    };
    let (rows, cols) = (n as u64, nf as u64);
    let pin = write(HandoffKind::Pin, "floor.pin");
    assert!(
        pin >= handoff_space(rows, cols, HandoffFormat::Pin, 0).floor,
        "PIN {pin} B"
    );
    let raw = write(HandoffKind::Raw, "floor.features.raw.json");
    assert!(
        raw >= handoff_space(rows, cols, HandoffFormat::Raw, 0).floor,
        "raw matrix {raw} B"
    );
    let parquet = write(HandoffKind::Parquet, "floor.features.parquet");
    assert!(
        parquet < rows * cols * 2,
        "a constant parquet handoff is {parquet} B, under 2 bytes a value"
    );
}

#[test]
fn the_nn_memmap_follows_the_workers_backend_choice() {
    let env = |pairs: &'static [(&'static str, &'static str)]| {
        move |k: &str| {
            pairs
                .iter()
                .find(|(name, _)| *name == k)
                .map(|(_, v)| v.to_string())
        }
    };
    let gib = 1u64 << 30;
    // 1M rows x 100 features: a 400 MB matrix, under the 4 GiB the auto threshold
    // never goes below.
    let (small, nf) = (1_000_000u64, 100u64);
    let pq = HandoffFormat::Parquet;
    // The worker's default (MUMDIA_NN_PARALLEL unset, empty or `auto`) and an explicit
    // count train keyed tasks in child processes, which map the matrix from a memmap
    // with `y` and `fold` beside it, whatever its size.
    let keyed = small * nf * 4 + small * 12;
    for pairs in [
        &[][..],
        &[("MUMDIA_NN_PARALLEL", "")][..],
        &[("MUMDIA_NN_PARALLEL", "AUTO")][..],
        &[("MUMDIA_NN_PARALLEL", "2")][..],
        &[("MUMDIA_NN_PARALLEL", "3"), ("MUMDIA_NN_STREAM", "0")][..],
    ] {
        let pairs: &'static [(&'static str, &'static str)] = pairs;
        assert_eq!(
            nn_memmap_bytes(true, small, nf, pq, 0, env(pairs)),
            keyed,
            "{pairs:?}"
        );
    }
    // Not the NN worker: nothing, whatever the environment.
    assert_eq!(
        nn_memmap_bytes(false, small, nf, pq, 0, env(&[("MUMDIA_NN_STREAM", "1")])),
        0
    );
    // The serial loop (`0`) holds the matrix in memory unless the worker streams.
    const SERIAL: (&str, &str) = ("MUMDIA_NN_PARALLEL", "0");
    assert_eq!(nn_memmap_bytes(true, small, nf, pq, 0, env(&[SERIAL])), 0);
    for forced in [
        &[SERIAL, ("MUMDIA_NN_STREAM", "1")][..],
        &[SERIAL, ("MUMDIA_NN_STREAM", "ON")][..],
    ] {
        let pairs: &'static [(&'static str, &'static str)] = forced;
        assert_eq!(
            nn_memmap_bytes(true, small, nf, pq, 0, env(pairs)),
            small * nf * 4
        );
    }
    // A 12 GB matrix may stream under auto; an explicit threshold decides it; `0`
    // never streams.
    let big = 30_000_000u64;
    assert!(big * nf * 4 > 4 * gib);
    assert_eq!(
        nn_memmap_bytes(true, big, nf, pq, 0, env(&[SERIAL])),
        big * nf * 4
    );
    assert_eq!(
        nn_memmap_bytes(
            true,
            big,
            nf,
            pq,
            0,
            env(&[SERIAL, ("MUMDIA_NN_STREAM_GB", "64")])
        ),
        0
    );
    assert_eq!(
        nn_memmap_bytes(
            true,
            small,
            nf,
            pq,
            0,
            env(&[SERIAL, ("MUMDIA_NN_STREAM_GB", "0.1")])
        ),
        small * nf * 4
    );
    assert_eq!(
        nn_memmap_bytes(
            true,
            big,
            nf,
            pq,
            0,
            env(&[SERIAL, ("MUMDIA_NN_STREAM", "0")])
        ),
        0
    );
    // For a PIN the worker compares the file size, not the decoded matrix.
    let pin = HandoffFormat::Pin;
    assert_eq!(
        nn_memmap_bytes(true, small, nf, pin, gib, env(&[SERIAL])),
        0
    );
    assert_eq!(
        nn_memmap_bytes(true, small, nf, pin, 5 * gib, env(&[SERIAL])),
        small * nf * 4
    );
}

#[test]
fn two_invocations_never_share_a_tag() {
    // A shared MUMDIA_SIDECAR_DIR: the same output stem and the same PID must still
    // give two invocations different files.
    let prefix = format!("{}_", std::process::id());
    let tags: std::collections::BTreeSet<String> = (0..64)
        .map(|_| invocation_tag("x/psms_scored.parquet"))
        .collect();
    assert_eq!(tags.len(), 64);
    for t in &tags {
        assert!(t.starts_with(&prefix), "{t}");
        assert_eq!(t.len(), prefix.len() + 12, "{t}");
        assert!(
            t[prefix.len()..].bytes().all(|c| c.is_ascii_hexdigit()),
            "{t}"
        );
    }
}

#[test]
fn the_sidecar_directory_is_named_by_its_handoff() {
    let paths = SidecarPaths {
        handoff: "D:/work/sc/rescore_x_1.features.parquet".to_string(),
        out: "D:/work/sc/rescore_x_1_out.parquet".to_string(),
        foldkeys: "D:/work/sc/rescore_x_1.foldkeys.parquet".to_string(),
        kind: HandoffKind::Parquet,
    };
    assert_eq!(paths.dir(), "D:/work/sc");
    assert_eq!(paths.format(), HandoffFormat::Parquet);
    assert_eq!(paths.files().len(), 3);
    let bare = SidecarPaths {
        handoff: "rescore.pin".to_string(),
        out: String::new(),
        foldkeys: String::new(),
        kind: HandoffKind::Pin,
    };
    assert_eq!(bare.dir(), ".");
    assert_eq!(bare.format(), HandoffFormat::Pin);
}

#[test]
fn a_failed_write_discards_every_file_of_the_invocation() {
    // The raw handoff has the most files: the description, the matrix, the metadata,
    // the fold keys and the output. A missing one is not an error.
    let paths = SidecarPaths {
        handoff: scratch("discard.features.raw.json"),
        out: scratch("discard_out.parquet"),
        foldkeys: scratch("discard.foldkeys.parquet"),
        kind: HandoffKind::Raw,
    };
    let files = paths.files();
    assert_eq!(files.len(), 5);
    for f in &files[1..] {
        std::fs::write(f, b"partial").unwrap();
    }
    paths.discard();
    assert!(
        files.iter().all(|f| !std::path::Path::new(f).exists()),
        "{files:?}"
    );
}

#[test]
fn the_collapse_is_skipped_exactly_when_no_candidate_repeats() {
    // The map `run` builds for the top-K collapse, as it builds it: the pair count it
    // ends with is `n` exactly when no (source, candidate_id) pair repeats.
    let map_says_unique = |source: &[u32], cid: &[u32]| {
        let pairs: std::collections::HashSet<(u32, u32)> =
            source.iter().copied().zip(cid.iter().copied()).collect();
        pairs.len() == cid.len()
    };
    let cases: Vec<(Vec<u32>, Vec<u32>)> = vec![
        (vec![], vec![]),
        (vec![0], vec![7]),
        (vec![0, 0, 0], vec![3, 1, 2]),
        // The same candidate in two runs is two candidates.
        (vec![0, 0, 1, 1], vec![5, 9, 5, 9]),
        // A repeat inside one run.
        (vec![0, 0, 1], vec![5, 5, 6]),
        (vec![0, 1, 1], vec![5, 6, 6]),
        // Ids on the 64-bit word edges.
        (vec![0, 0, 0], vec![63, 64, 0]),
        (vec![0, 0], vec![64, 64]),
    ];
    for (source, cid) in &cases {
        assert_eq!(
            every_candidate_is_unique(source, cid),
            map_says_unique(source, cid),
            "{source:?} {cid:?}"
        );
    }
    // A source that goes back down cannot be decided by the per-source bitset, even
    // when every pair is unique: the map is asked instead.
    assert!(map_says_unique(&[1, 0], &[4, 4]));
    assert!(!every_candidate_is_unique(&[1, 0], &[4, 4]));
}

#[test]
fn sidecar_scores_require_exact_unique_finite_coverage() {
    assert_eq!(
        align_sidecar_scores(&[1, 0], &[2.0, 1.0], 2, "test").unwrap(),
        vec![1.0, 2.0]
    );
    assert!(align_sidecar_scores(&[0], &[1.0], 2, "test").is_err());
    assert!(align_sidecar_scores(&[0, 0], &[1.0, 2.0], 2, "test").is_err());
    assert!(align_sidecar_scores(&[0, 2], &[1.0, 2.0], 2, "test").is_err());
    assert!(align_sidecar_scores(&[0, 1], &[1.0, f64::NAN], 2, "test").is_err());
}

/// Shadow demotion is per run. Precursor P (cid 1) is accepted in both runs and scores
/// higher in run 1, so a first pass grouped on the precursor alone accepted it in run 1
/// only. Its run-0 borrower S must still be demoted, and D, which co-elutes only with
/// P's run-1 apex, must not be: a lender in one run never demotes a row of another.
#[test]
fn a_precursor_accepted_in_two_runs_lends_in_each_run_and_only_there() {
    let win = scratch("shadow_runs_iw.parquet");
    write_table(
        &win,
        vec![
            Col::U32("window_id".into(), vec![0]),
            Col::F64("target".into(), vec![410.0]),
            Col::F64("lower".into(), vec![400.0]),
            Col::F64("upper".into(), vec![420.0]),
        ],
    )
    .unwrap();
    // S (cid 2) and D (cid 3) share 3 of P's 4 fragments.
    let frag = scratch("shadow_runs_frag.parquet");
    let (lender, borrower) = (
        [200.0, 300.0, 400.0, 500.0],
        [200.001, 300.001, 400.001, 650.0],
    );
    write_table(
        &frag,
        vec![
            Col::U32(
                "candidate_id".into(),
                vec![1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
            ),
            Col::F64("mz".into(), [lender, borrower, borrower].concat()),
        ],
    )
    .unwrap();
    // (source, precursor, cid, apex_rt, precursor_mz, score): P, S and D in run 0, P in
    // run 1, then 100 fillers per run outside the window, so with no decoy every target
    // passes the first pass at q = 1 / 204.
    let mut rows: Vec<(u32, u32, u32, f64, f64, f64)> = vec![
        (0, 0, 1, 100.0, 410.0, 4.0),
        (0, 1, 2, 101.0, 405.0, 3.0),
        (0, 2, 3, 200.0, 405.0, 3.0),
    ];
    rows.extend((0..100).map(|k| (0, 10 + k, 100 + k, 300.0, 900.0, 1.0)));
    rows.push((1, 0, 1, 200.0, 410.0, 5.0));
    rows.extend((0..100).map(|k| (1, 200 + k, 300 + k, 300.0, 900.0, 1.0)));
    let n = rows.len();
    let source: Vec<u32> = rows.iter().map(|r| r.0).collect();
    let precursor_id: Vec<u32> = rows.iter().map(|r| r.1).collect();
    let cid: Vec<u32> = rows.iter().map(|r| r.2).collect();
    let base: Vec<u32> = cid.iter().map(|c| c * 10).collect();
    let apex_rt: Vec<f64> = rows.iter().map(|r| r.3).collect();
    let mz: Vec<f64> = rows.iter().map(|r| r.4).collect();
    let mut scores: Vec<f64> = rows.iter().map(|r| r.5).collect();
    let windows = vec![win.clone(), win];
    let no = vec![false; n];
    let before = scores.clone();
    shadow_demote(
        &mut scores,
        &source,
        &precursor_id,
        &cid,
        &base,
        &apex_rt,
        &mz,
        &vec![0; n],
        &no,
        &no,
        &vec![true; n],
        QMode::Decoy,
        &RescoreConfig::default(),
        &crate::stages::shadow::ShadowInputs::new(&frag, &windows),
    )
    .unwrap();
    // Only S moves, to the floor: the lowest score minus 1.
    let moved: Vec<(usize, f64)> = (0..n)
        .filter(|&i| scores[i] != before[i])
        .map(|i| (i, scores[i]))
        .collect();
    assert_eq!(moved, vec![(1, 0.0)]);
}

#[test]
fn picked_peptide_exact_tie_is_won_by_decoy() {
    // The target is deliberately first: row order must not win an exact
    // paired target/decoy tie.
    let mut keys = vec![0u32, 0u32];
    let mut scores = vec![5.0, 5.0];
    let mut decoys = vec![false, true];
    let mut entrapments = vec![false, false];
    let mut real = vec![true, false];
    for key in 1..=100 {
        keys.push(key);
        scores.push(4.0 - key as f64 * 0.01);
        decoys.push(false);
        entrapments.push(false);
        real.push(true);
    }

    let q = grouped_q(
        &keys,
        &scores,
        &decoys,
        &entrapments,
        &real,
        QMode::Decoy,
        1.0,
    );
    assert_eq!(q[0], 1.0, "tied target must be the losing sibling");
    assert!(q[1] < 0.05, "tied decoy should own the picked-group q");
}

/// `grouped_q` exactly as it was before the dense rewrite: a `HashMap` keyed on the
/// group id, read back out through `best.keys()` and a second `HashMap` of q-values.
/// The tests below pin the rewrite against THIS, not against its own shape.
fn grouped_q_hashed(
    keys: &[u32],
    scores: &[f64],
    is_decoy: &[bool],
    is_entrapment: &[bool],
    is_real: &[bool],
    qmode: QMode,
    ratio: f64,
) -> Vec<f64> {
    let n = scores.len();
    let mut best: HashMap<u32, (f64, bool, bool, bool, usize)> = HashMap::new();
    for i in 0..n {
        if matches!(qmode, QMode::Entrapment) && is_decoy[i] {
            continue;
        }
        let e = best.entry(keys[i]).or_insert((
            f64::NEG_INFINITY,
            is_decoy[i],
            is_entrapment[i],
            is_real[i],
            i,
        ));
        let incoming_null = match qmode {
            QMode::Decoy => is_decoy[i],
            QMode::Entrapment => is_entrapment[i],
        };
        let current_null = match qmode {
            QMode::Decoy => e.1,
            QMode::Entrapment => e.2,
        };
        if scores[i] > e.0 || (scores[i] == e.0 && incoming_null && !current_null) {
            *e = (scores[i], is_decoy[i], is_entrapment[i], is_real[i], i);
        }
    }
    let ks: Vec<u32> = best.keys().cloned().collect();
    let qv = match qmode {
        QMode::Decoy => {
            let sd: Vec<(f64, bool)> = ks.iter().map(|k| (best[k].0, best[k].1)).collect();
            target_decoy_q(&sd)
        }
        QMode::Entrapment => {
            let sc: Vec<f64> = ks.iter().map(|k| best[k].0).collect();
            let e: Vec<bool> = ks.iter().map(|k| best[k].2).collect();
            let r: Vec<bool> = ks.iter().map(|k| best[k].3).collect();
            entrapment_q(&sc, &e, &r, ratio)
        }
    };
    let qmap: HashMap<u32, f64> = ks.into_iter().zip(qv).collect();
    let mut out = vec![1.0f64; n];
    for (key, (_, _, _, _, row)) in best {
        out[row] = qmap[&key];
    }
    out
}

/// A deterministic generator: populations with exact score ties (which is what the
/// tie-break arm exists for), both labels, entrapment rows, and the two degenerate
/// scores the `or_insert` placeholder interacts with.
struct GroupedQPopulation {
    keys: Vec<u32>,
    scores: Vec<f64>,
    is_decoy: Vec<bool>,
    is_entrapment: Vec<bool>,
    is_real: Vec<bool>,
}

fn grouped_q_population(n: usize, group_stride: u32, seed: u64) -> GroupedQPopulation {
    let mut x = seed | 1;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut keys = Vec::with_capacity(n);
    let mut scores = Vec::with_capacity(n);
    let mut is_decoy = Vec::with_capacity(n);
    let mut is_entrapment = Vec::with_capacity(n);
    let mut is_real = Vec::with_capacity(n);
    for _ in 0..n {
        let r = next();
        // Few groups relative to rows, so most groups really compete.
        keys.push((r % (n as u64 / 3 + 1)) as u32 * group_stride);
        // A coarse score grid forces exact ties.
        scores.push(match r % 41 {
            0 => f64::NEG_INFINITY,
            1 => f64::NAN,
            k => (k % 7) as f64,
        });
        let d = r % 5 == 0;
        let e = !d && r % 11 == 0;
        is_decoy.push(d);
        is_entrapment.push(e);
        is_real.push(!d && !e);
    }
    GroupedQPopulation {
        keys,
        scores,
        is_decoy,
        is_entrapment,
        is_real,
    }
}

#[test]
fn the_dense_group_reduction_reproduces_the_hashed_one() {
    // The output-equality claim of the dense rewrite, against the previous
    // implementation rather than against the new shape, in both q modes and on both
    // arms of the density gate. At 4,000 rows and ~1,334 groups, `group_stride` 1
    // indexes the keys directly (span 1,334) and 100_000 blows the span past the gate
    // and interns. Stride 9 is the case that matters most here: span 12,002 over
    // 4,000 rows is the band a `span <= 4n` gate indexed directly and `span <= n`
    // interns, so this is the population whose ARM the gate change moved, compared
    // against a reference that has no gate at all.
    assert_eq!(
        std::mem::size_of::<u32>(),
        4,
        "the dense array's per-group cost is one 4-byte u32 row index"
    );
    for stride in [1u32, 9, 15, 100_000] {
        for seed in [1u64, 2, 3, 4] {
            let p = grouped_q_population(4_000, stride, seed);
            let (keys, scores) = (&p.keys, &p.scores);
            let (d, e, r) = (&p.is_decoy, &p.is_entrapment, &p.is_real);
            for qmode in [QMode::Decoy, QMode::Entrapment] {
                let want = grouped_q_hashed(keys, scores, d, e, r, qmode, 1.5);
                let got = grouped_q(keys, scores, d, e, r, qmode, 1.5);
                assert_eq!(
                    want.iter().map(|q| q.to_bits()).collect::<Vec<_>>(),
                    got.iter().map(|q| q.to_bits()).collect::<Vec<_>>(),
                    "stride {stride} seed {seed}"
                );
            }
        }
    }
    // Empty input, and a population whose every row is skipped in entrapment mode.
    assert!(grouped_q(&[], &[], &[], &[], &[], QMode::Decoy, 1.0).is_empty());
    assert_eq!(
        grouped_q(
            &[3, 3],
            &[1.0, 2.0],
            &[true, true],
            &[false, false],
            &[false, false],
            QMode::Entrapment,
            1.0
        ),
        vec![1.0, 1.0]
    );
}

#[test]
fn a_sparse_key_space_does_not_allocate_by_its_span() {
    // The guard the dense path needs: `base_peptide_id` is dense over the LIBRARY, so
    // a competed table of a few rows can carry ids in the hundreds of millions, and an
    // array indexed by them would be gigabytes. The gate must send that to the
    // interning arm, and the interning arm must number the groups 0..k.
    let sparse: Vec<u32> = vec![900_000_000, 12, 900_000_000, 4_000_000];
    let (ids, span) = dense_group_ids(&sparse);
    assert_eq!(span, 3, "one slot per distinct group, not per id value");
    assert_eq!(ids.as_ref(), &[0u32, 1, 0, 2]);

    // Dense enough to index directly: the ids are the keys themselves.
    let dense: Vec<u32> = (0..64u32).collect();
    let (ids, span) = dense_group_ids(&dense);
    assert_eq!(span, 64);
    assert_eq!(ids.as_ref(), dense.as_slice());

    // With 4-byte u32 slots, the direct-index gate is `span <= 4 * n` (`8_000` for
    // `n = 2_000`): `i * 3` (`span = 5_998 <= 8_000`) indexes directly (`Cow::Borrowed`),
    // while `i * 5` (`span = 9_996 > 8_000`) interns via `FastMap` (`Cow::Owned`).
    let banded_in: Vec<u32> = (0..2_000u32).map(|i| i * 3).collect();
    let (ids, span) = dense_group_ids(&banded_in);
    assert!(matches!(ids, std::borrow::Cow::Borrowed(_)));
    assert_eq!(span, 5_998);
    assert_eq!(ids[0], 0);
    assert_eq!(ids[1_999], 5_997);

    let banded_out: Vec<u32> = (0..2_000u32).map(|i| i * 5).collect();
    let (ids, span) = dense_group_ids(&banded_out);
    assert!(matches!(ids, std::borrow::Cow::Owned(_)));
    assert_eq!(
        span, 2_000,
        "a span of 9,996 over 2,000 rows must intern rather than index"
    );
    assert_eq!(ids[0], 0);
    assert_eq!(ids[1_999], 1_999);
}

#[test]
fn entrapment_group_competition_excludes_decoys() {
    // A target and its paired decoy SHARE `base_peptide_id`, which is the grouping
    // key. Under entrapment q, `incoming_null` is `is_entrapment`, false for both, so
    // the group winner used to be whichever simply scored higher. When that was the
    // decoy, its tuple counted toward neither the entrapment nor the real population
    // -- the group vanished from the analysis -- and the real target was assigned 1.0.
    // The leak metric and the target count are both computed from this q, so the
    // FDR-validity instrument was measured on a decoy-thinned population.
    //
    // Group 7: a decoy outscoring its real target. Group 8: a real target alone.
    let keys = vec![7u32, 7u32, 8u32];
    let scores = vec![1.0, 9.0, 5.0];
    let is_decoy = vec![false, true, false];
    let is_entrapment = vec![false, false, false];
    let is_real = vec![true, false, true];

    let q = grouped_q(
        &keys,
        &scores,
        &is_decoy,
        &is_entrapment,
        &is_real,
        QMode::Entrapment,
        1.0,
    );
    // The real target of group 7 keeps a meaningful q: the decoy did not delete it.
    assert!(
        q[0] < 1.0,
        "the real target must survive the group, got q = {:?}",
        q
    );
    // The decoy itself gets no entrapment-calibrated group q.
    assert_eq!(q[1], 1.0);
    assert!(q[2] < 1.0);

    // Decoy mode is unchanged: there the decoy IS the null and must compete, and an
    // exact tie goes to it.
    let qd = grouped_q(
        &keys,
        &scores,
        &is_decoy,
        &is_entrapment,
        &is_real,
        QMode::Decoy,
        1.0,
    );
    assert_eq!(
        qd[0], 1.0,
        "picked-TDC: the higher-scoring decoy wins group 7"
    );
    assert!(qd[1] <= 1.0);
}

#[test]
fn stream_to_handoff_and_few_decoys_skip_feature_matrix_ceiling_while_native_tda_enforces_it() {
    let tiny_ceiling = MemoryBudget::Gib(1e-9);
    // (1) stream_to_handoff (NnTorch + strict + python + min_train_decoys=0) skips the
    // RAM ceiling and proceeds into streaming + sidecar spawn.
    let competed = scratch("ceil_stream_competed.parquet");
    crafted_competed_table(&competed, 24);
    let work = scratch("ceil_stream_work");
    let out = scratch("ceil_stream_scored.parquet");
    let cfg = RescoreConfig {
        classifier: RescorerKind::NnTorch,
        strict: true,
        python: Some(
            std::env::current_exe()
                .unwrap()
                .to_string_lossy()
                .into_owned(),
        ),
        min_train_decoys: 0,
        max_feature_matrix_gib: tiny_ceiling,
        ..Default::default()
    };
    let err = run(RescoreParams {
        competed: std::slice::from_ref(&competed),
        sources: None,
        out: &out,
        work_dir: &work,
        script_dir: "scripts",
        cfg: &cfg,
        config_hash: "test",
        shadow: None,
    })
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("NnTorch sidecar failed") && err.contains("strict"),
        "expected stream_to_handoff to skip ceiling and reach sidecar launch: {err}"
    );
    assert!(
        !err.contains("rescore feature matrix would be"),
        "stream_to_handoff must skip the FeatureMatrix RAM ceiling: {err}"
    );

    // (2) few_decoys (24 rows, 12 decoys < default min_train_decoys=100) skips the RAM
    // ceiling on clean input and still rejects non-finite features / precursor_mz via the
    // zero-alloc validation stream with exact bail_non_finite messages.
    let few_work = scratch("ceil_few_clean_work");
    let few_out = scratch("ceil_few_clean_scored.parquet");
    let few_cfg = RescoreConfig {
        classifier: RescorerKind::NnTorch,
        strict: true,
        python: Some("mumdia-no-such-interpreter-for-this-test".to_string()),
        max_feature_matrix_gib: tiny_ceiling,
        ..Default::default()
    };
    run(RescoreParams {
        competed: std::slice::from_ref(&competed),
        sources: None,
        out: &few_out,
        work_dir: &few_work,
        script_dir: "scripts",
        cfg: &few_cfg,
        config_hash: "test",
        shadow: None,
    })
    .unwrap();
    let rep: serde_json::Value =
        mumdia_io::json::read_json(&format!("{few_out}.report.json")).unwrap();
    assert_eq!(
        rep["params"]["classifier"],
        json!("prelim_score_few_decoys")
    );
    no_handoff_rubble(&few_work);

    for (tag, nan_feat, nan_mz, expect) in [
        (
            "feat",
            Some(3),
            None,
            "rescore input contains non-finite feature 'feat_b' at flat row 3: NaN",
        ),
        (
            "mz",
            None,
            Some(2),
            "rescore input contains non-finite prelim_score/precursor_mz at flat row 2",
        ),
    ] {
        let bad = scratch(&format!("ceil_few_bad_{tag}_competed.parquet"));
        crafted_competed_table_planting(&bad, 24, nan_feat, nan_mz);
        let bad_work = scratch(&format!("ceil_few_bad_{tag}_work"));
        let bad_out = scratch(&format!("ceil_few_bad_{tag}_scored.parquet"));
        let err = run(RescoreParams {
            competed: &[bad],
            sources: None,
            out: &bad_out,
            work_dir: &bad_work,
            script_dir: "scripts",
            cfg: &few_cfg,
            config_hash: "test",
            shadow: None,
        })
        .unwrap_err()
        .to_string();
        assert_eq!(err, expect, "few_decoys ({tag})");
        no_handoff_rubble(&bad_work);
    }

    // (3) NativeTda with min_train_decoys=0 allocates a FeatureMatrix and enforces the ceiling.
    let native_work = scratch("ceil_native_work");
    let native_out = scratch("ceil_native_scored.parquet");
    let native_cfg = RescoreConfig {
        classifier: RescorerKind::NativeTda,
        min_train_decoys: 0,
        max_feature_matrix_gib: tiny_ceiling,
        ..Default::default()
    };
    let err = run(RescoreParams {
        competed: &[competed],
        sources: None,
        out: &native_out,
        work_dir: &native_work,
        script_dir: "scripts",
        cfg: &native_cfg,
        config_hash: "test",
        shadow: None,
    })
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("rescore feature matrix would be"),
        "expected NativeTda to enforce the FeatureMatrix RAM ceiling: {err}"
    );
}

#[test]
fn non_strict_sidecar_drops_matrix_before_spawn_and_reloads_on_native_fallback() {
    let default_pf_min = RescoreConfig::default().prefilter_min_psms;
    for (tag, rows, prefilter_min_psms, prefilter_features) in [
        ("24", 24usize, default_pf_min, None),
        ("600_pf", 600usize, 0usize, Some(vec!["feat_a".to_string()])),
    ] {
        let competed = scratch(&format!("nonstrict_{tag}_competed.parquet"));
        crafted_competed_table(&competed, rows);

        let ref_out = scratch(&format!("nonstrict_{tag}_native_scored.parquet"));
        let ref_work = scratch(&format!("nonstrict_{tag}_native_work"));
        let ref_cfg = RescoreConfig {
            classifier: RescorerKind::NativeTda,
            min_train_decoys: 0,
            prefilter_min_psms,
            prefilter_features: prefilter_features.clone(),
            ..Default::default()
        };
        run(RescoreParams {
            competed: std::slice::from_ref(&competed),
            sources: None,
            out: &ref_out,
            work_dir: &ref_work,
            script_dir: "scripts",
            cfg: &ref_cfg,
            config_hash: "test",
            shadow: None,
        })
        .unwrap();
        let want_bytes = std::fs::read(&ref_out).unwrap();

        for classifier in [RescorerKind::NnTorch, RescorerKind::Mokapot] {
            let label = format!("{classifier:?}").to_lowercase();
            let work = scratch(&format!("nonstrict_{tag}_{label}_work"));
            let out = scratch(&format!("nonstrict_{tag}_{label}_scored.parquet"));
            let cfg = RescoreConfig {
                classifier,
                strict: false,
                python: Some("mumdia-no-such-interpreter-for-this-test".to_string()),
                min_train_decoys: 0,
                prefilter_min_psms,
                prefilter_features: prefilter_features.clone(),
                ..Default::default()
            };
            run(RescoreParams {
                competed: std::slice::from_ref(&competed),
                sources: None,
                out: &out,
                work_dir: &work,
                script_dir: "scripts",
                cfg: &cfg,
                config_hash: "test",
                shadow: None,
            })
            .unwrap();
            no_handoff_rubble(&work);
            let rep: serde_json::Value =
                mumdia_io::json::read_json(&format!("{out}.report.json")).unwrap();
            assert_eq!(
                rep["params"]["classifier"],
                json!("native_tda"),
                "{tag}/{label}"
            );
            assert_eq!(
                std::fs::read(&out).unwrap(),
                want_bytes,
                "fallback reload must produce byte-identical psms_scored.parquet ({tag}/{label})"
            );
        }
    }
}

#[test]
fn stream_to_handoff_with_min_train_decoys_zero_aborts_early_on_non_finite() {
    use mumdia_core::config::Handoff;
    let cases = [
        (
            "feat_only",
            Some(3),
            None,
            "rescore input contains non-finite feature 'feat_b' at flat row 3: NaN",
        ),
        (
            "mz_only",
            None,
            Some(2),
            "rescore input contains non-finite prelim_score/precursor_mz at flat row 2",
        ),
        (
            "scalar_first",
            Some(5),
            Some(2),
            "rescore input contains non-finite prelim_score/precursor_mz at flat row 2",
        ),
        (
            "feat_first",
            Some(1),
            Some(4),
            "rescore input contains non-finite feature 'feat_b' at flat row 1: NaN",
        ),
        (
            "tie_goes_to_feat",
            Some(3),
            Some(3),
            "rescore input contains non-finite feature 'feat_b' at flat row 3: NaN",
        ),
    ];
    for handoff in [Handoff::Raw, Handoff::Parquet] {
        let fmt = format!("{handoff:?}").to_lowercase();
        for (case, nan_feat, nan_mz, expect) in cases {
            let tag = format!("stream0_{fmt}_{case}");
            let competed = scratch(&format!("{tag}_competed.parquet"));
            crafted_competed_table_planting(&competed, 24, nan_feat, nan_mz);
            let work = scratch(&format!("{tag}_work"));
            let out = scratch(&format!("{tag}_scored.parquet"));
            let cfg = RescoreConfig {
                classifier: RescorerKind::NnTorch,
                strict: true,
                python: Some("mumdia-no-such-interpreter-for-this-test".to_string()),
                handoff,
                min_train_decoys: 0,
                ..Default::default()
            };
            let err = run(RescoreParams {
                competed: &[competed],
                sources: None,
                out: &out,
                work_dir: &work,
                script_dir: "scripts",
                cfg: &cfg,
                config_hash: "test",
                shadow: None,
            })
            .unwrap_err()
            .to_string();
            assert_eq!(err, expect, "{tag}");
            no_handoff_rubble(&work);
        }
    }
}

#[test]
fn load_feature_matrix_validated_aborts_early_with_exact_tie_break() {
    let names = vec!["feat_a".to_string(), "feat_b".to_string()];
    let cases = [
        (
            "feat_only",
            Some(3),
            None,
            "rescore input contains non-finite feature 'feat_b' at flat row 3: NaN",
        ),
        (
            "scalar_only",
            None,
            Some(3),
            "rescore input contains non-finite prelim_score/precursor_mz at flat row 3",
        ),
        (
            "scalar_first",
            Some(5),
            Some(2),
            "rescore input contains non-finite prelim_score/precursor_mz at flat row 2",
        ),
        (
            "feat_first",
            Some(1),
            Some(4),
            "rescore input contains non-finite feature 'feat_b' at flat row 1: NaN",
        ),
        (
            "tie_goes_to_feat",
            Some(3),
            Some(3),
            "rescore input contains non-finite feature 'feat_b' at flat row 3: NaN",
        ),
    ];
    for (case, nan_feat, nan_mz, expect) in cases {
        let competed = scratch(&format!("valmat_{case}_competed.parquet"));
        crafted_competed_table_planting(&competed, 24, nan_feat, nan_mz);
        let table = TableFile::open(&competed).unwrap();
        let direct_err = load_feature_matrix_validated_open(
            std::slice::from_ref(&table),
            &names,
            24,
            None,
            nan_mz,
        )
        .err()
        .expect("must abort on non-finite value")
        .to_string();
        assert_eq!(direct_err, expect, "direct/{case}");

        let work = scratch(&format!("valmat_{case}_work"));
        let out = scratch(&format!("valmat_{case}_scored.parquet"));
        let cfg = RescoreConfig {
            classifier: RescorerKind::NativeTda,
            min_train_decoys: 0,
            ..Default::default()
        };
        let run_err = run(RescoreParams {
            competed: &[competed],
            sources: None,
            out: &out,
            work_dir: &work,
            script_dir: "scripts",
            cfg: &cfg,
            config_hash: "test",
            shadow: None,
        })
        .unwrap_err()
        .to_string();
        assert_eq!(run_err, expect, "run/{case}");
    }
}

#[test]
fn streaming_prefilter_is_bit_identical_to_matrix_prefilter() {
    use crate::rescoring::prefilter_decoy_cut_mask;

    type PairFixture = (Vec<String>, Vec<bool>, Vec<u32>, Vec<f64>, Vec<f64>);
    let cols: Vec<String> = vec!["f0".into(), "f1".into(), "f2".into()];
    let write_pair = |tag: &str,
                      rows_a: usize,
                      rows_b: usize,
                      make_row: &dyn Fn(usize) -> (bool, u32, f64, f64, [f32; 3])|
     -> PairFixture {
        let total = rows_a + rows_b;
        let mut is_decoy = Vec::with_capacity(total);
        let mut base = Vec::with_capacity(total);
        let mut prelim = Vec::with_capacity(total);
        let mut seed = Vec::with_capacity(total);
        let mut feats: Vec<Vec<f32>> = (0..3).map(|_| Vec::with_capacity(total)).collect();
        for i in 0..total {
            let (d, b, p, s, f) = make_row(i);
            is_decoy.push(d);
            base.push(b);
            prelim.push(p);
            seed.push(s);
            for j in 0..3 {
                feats[j].push(f[j]);
            }
        }
        let pa = scratch(&format!("pf_{tag}_a.parquet"));
        let pb = scratch(&format!("pf_{tag}_b.parquet"));
        for (path, lo, hi) in [(&pa, 0usize, rows_a), (&pb, rows_a, total)] {
            write_table(
                path,
                vec![
                    Col::F32("f0".into(), feats[0][lo..hi].to_vec()),
                    Col::F32("f1".into(), feats[1][lo..hi].to_vec()),
                    Col::F32("f2".into(), feats[2][lo..hi].to_vec()),
                    Col::F32(
                        PREFILTER_SEED_COLUMN.into(),
                        seed[lo..hi].iter().map(|&v| v as f32).collect(),
                    ),
                ],
            )
            .unwrap();
        }
        (vec![pa, pb], is_decoy, base, prelim, seed)
    };

    let assert_same = |label: &str,
                       competed: &[String],
                       has_seed: bool,
                       is_decoy: &[bool],
                       base: &[u32],
                       prelim: &[f64],
                       seed: &[f64],
                       folds: usize,
                       max_train_rows: usize,
                       train_fdr: f64| {
        let (mat, _) = load_feature_matrix(competed, &cols, is_decoy.len(), None).unwrap();
        let ref_scores = prefilter_scores(PrefilterInput {
            features: &mat,
            is_decoy,
            fold_key: base,
            init_score: prelim,
            fallback_init: has_seed.then_some(seed),
            folds,
            max_train_rows,
            num_iter: 3,
            train_fdr,
        });
        let got = prefilter::stream_prefilter_scores(
            competed,
            &cols,
            has_seed,
            is_decoy,
            base,
            prelim,
            folds,
            max_train_rows,
            3,
            train_fdr,
        )
        .unwrap();
        match (ref_scores, got) {
            (Some(want), prefilter::StreamPrefilter::Scores(got)) => {
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{label}: scores differ"
                );
            }
            (None, prefilter::StreamPrefilter::Skip(_)) => {}
            (want, got) => panic!(
                "{label}: outcome mismatch (ref={}, got={})",
                want.is_some(),
                matches!(got, prefilter::StreamPrefilter::Scores(_))
            ),
        }
    };

    // 1. Normal strided path (`max_train_rows < outside.len()`) across two files.
    let (competed, is_decoy, base, prelim, seed) = write_pair("strided", 170, 130, &|i| {
        let d = i % 2 == 1;
        let p = if d {
            1.0 + (i % 13) as f64 * 0.05
        } else {
            8.0 + (i % 17) as f64 * 0.07
        };
        let f0 = if d { -1.5 } else { 2.5 } + (i % 11) as f32 * 0.1;
        let f1 = (i % 7) as f32 * 0.25 - if d { 0.4 } else { -0.4 };
        let f2 = (i % 5) as f32 * 0.1;
        (d, (i / 2) as u32, p, p, [f0, f1, f2])
    });
    assert_same(
        "strided", &competed, true, &is_decoy, &base, &prelim, &seed, 3, 80, 0.01,
    );
    // Verify `prefilter::prefilter_mask` matches the matrix cut mask bit for bit.
    let cfg = RescoreConfig {
        prefilter_features: Some(cols.clone()),
        prefilter_min_psms: 100,
        min_train_decoys: 100,
        prefilter_keep_decoys: 0.8,
        folds: 3,
        train_fdr: 0.01,
        ..Default::default()
    };
    let params = RescoreParams {
        competed: &competed,
        sources: None,
        out: "",
        work_dir: "",
        script_dir: "scripts",
        cfg: &cfg,
        config_hash: "test",
        shadow: None,
    };
    let got_mask = prefilter::prefilter_mask(&params, &cols, &is_decoy, &base, &prelim, 300)
        .unwrap()
        .expect("prefilter should run");
    let (mat, _) = load_feature_matrix(&competed, &cols, 300, None).unwrap();
    let ref_scores = prefilter_scores(PrefilterInput {
        features: &mat,
        is_decoy: &is_decoy,
        fold_key: &base,
        init_score: &prelim,
        fallback_init: None,
        folds: 3,
        max_train_rows: 400_000,
        num_iter: 3,
        train_fdr: 0.01,
    })
    .unwrap();
    let ref_mask = KeepMask::from_bools(&prefilter_decoy_cut_mask(&ref_scores, &is_decoy, 0.8));
    assert_eq!(got_mask.kept(), ref_mask.kept());
    for i in 0..300 {
        assert_eq!(got_mask.get(i), ref_mask.get(i), "row {i}");
    }

    // 2. `best_single_column` start + looser FDR fallback (0.05 / 0.1).
    let (competed, is_decoy, base, prelim, seed) = write_pair("bestcol", 90, 90, &|i| {
        let d = i % 2 == 1;
        // Decoy scores intentionally dominate prelim_score so init_score gives 0 targets.
        let p = if d { 50.0 } else { 1.0 } + (i % 9) as f64 * 0.01;
        let f0 = if d {
            (i % 19) as f32 * 0.1
        } else {
            10.0 + (i % 13) as f32 * 0.1
        };
        let f1 = if i % 4 == 0 { 1.0 } else { -1.0 };
        let f2 = (i % 7) as f32 * 0.2;
        (d, (i / 2) as u32, p, p, [f0, f1, f2])
    });
    assert_same(
        "bestcol", &competed, false, &is_decoy, &base, &prelim, &seed, 3, 200, 0.01,
    );

    // 3. Single-cell fallback: confident targets fall strictly off the stride sample.
    // Put targets with high score at positions that land on `outside_pos % 3 == 1` across
    // fold 0 (`base = 0,1,2,...`), so `stride = 3` misses them on the initial pass.
    let (competed, is_decoy, base, prelim, seed) = write_pair("fallback", 150, 150, &|i| {
        let d = i % 2 == 1;
        let b = (i % 3) as u32;
        let off_stride_target = !d && (i % 6 == 2 || i % 6 == 4);
        let p = if !d && i % 6 == 4 {
            100.0 + i as f64 * 0.01
        } else if d {
            5.0 + (i % 11) as f64 * 0.1
        } else {
            1.0 + (i % 13) as f64 * 0.05
        };
        let alt = if off_stride_target {
            200.0 + i as f64 * 0.01
        } else if d {
            2.0
        } else {
            0.5
        };
        let f0 = if d { -2.0 } else { 2.0 } + (i % 7) as f32 * 0.1;
        let f1 = (i % 5) as f32 * 0.3;
        let f2 = (i % 9) as f32 * 0.05;
        (d, b, p, alt, [f0, f1, f2])
    });
    assert_same(
        "fallback_prelim",
        &competed,
        false,
        &is_decoy,
        &base,
        &prelim,
        &seed,
        3,
        60,
        0.01,
    );
    assert_same(
        "fallback_seed",
        &competed,
        true,
        &is_decoy,
        &base,
        &prelim,
        &seed,
        3,
        60,
        0.01,
    );

    // 4. Single fold (`outside_len == 0` -> Skip / None).
    let single_base = vec![42u32; is_decoy.len()];
    assert_same(
        "single_fold",
        &competed,
        false,
        &is_decoy,
        &single_base,
        &prelim,
        &seed,
        3,
        60,
        0.01,
    );

    // 5. Planted NaN feature -> Skip / None.
    let nan_path = scratch("pf_nan.parquet");
    let mut f0_nan = vec![1.0f32; 60];
    f0_nan[17] = f32::NAN;
    write_table(
        &nan_path,
        vec![
            Col::F32("f0".into(), f0_nan),
            Col::F32("f1".into(), vec![2.0; 60]),
            Col::F32("f2".into(), vec![3.0; 60]),
        ],
    )
    .unwrap();
    let d60: Vec<bool> = (0..60).map(|i| i % 2 == 1).collect();
    let b60: Vec<u32> = (0..60).map(|i| i / 2).collect();
    let p60: Vec<f64> = (0..60).map(|i| i as f64).collect();
    let nan_got = prefilter::stream_prefilter_scores(
        &[nan_path],
        &cols,
        false,
        &d60,
        &b60,
        &p60,
        3,
        60,
        3,
        0.01,
    )
    .unwrap();
    assert!(matches!(nan_got, prefilter::StreamPrefilter::Skip(_)));

    // 6. Wide schema (d = 35, non-multiple of 8) parity between matrix and streaming paths.
    let cols35: Vec<String> = (0..35).map(|j| format!("w{j}")).collect();
    let n35 = 300usize;
    let mut is_decoy35 = Vec::with_capacity(n35);
    let mut base35 = Vec::with_capacity(n35);
    let mut prelim35 = Vec::with_capacity(n35);
    let mut feat_cols35: Vec<Vec<f32>> = (0..35).map(|_| Vec::with_capacity(n35)).collect();
    let mut state = 0xD1B5_4A32_D192_ED03u64;
    let mut next_u = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / 16_777_216.0
    };
    for i in 0..n35 {
        let d = i % 2 == 1;
        is_decoy35.push(d);
        base35.push((i / 2) as u32);
        prelim35.push(if d { 1.0 } else { 8.0 } + (i % 13) as f64 * 0.05);
        for (j, col) in feat_cols35.iter_mut().enumerate() {
            let v = match j {
                0 => (if d { -1.5 } else { 2.5 }) + next_u(),
                1 => 7.0,                                   // constant column guard
                2 => 1e6 + 0.1 * ((i % 101) as f32 - 50.0), // centered fallback arm
                _ => next_u() - 0.5,
            };
            col.push(v);
        }
    }
    let pa35 = scratch("pf_w35_a.parquet");
    let pb35 = scratch("pf_w35_b.parquet");
    for (path, lo, hi) in [(&pa35, 0usize, 160usize), (&pb35, 160usize, n35)] {
        let table_cols: Vec<Col> = cols35
            .iter()
            .zip(feat_cols35.iter())
            .map(|(name, vals)| Col::F32(name.clone(), vals[lo..hi].to_vec()))
            .collect();
        write_table(path, table_cols).unwrap();
    }
    let paths35 = vec![pa35, pb35];
    let (mat35, _) = load_feature_matrix(&paths35, &cols35, n35, None).unwrap();
    let want35 = prefilter_scores(PrefilterInput {
        features: &mat35,
        is_decoy: &is_decoy35,
        fold_key: &base35,
        init_score: &prelim35,
        fallback_init: None,
        folds: 3,
        max_train_rows: 120,
        num_iter: 3,
        train_fdr: 0.01,
    })
    .expect("wide prefilter should fit");
    let got35 = match prefilter::stream_prefilter_scores(
        &paths35,
        &cols35,
        false,
        &is_decoy35,
        &base35,
        &prelim35,
        3,
        120,
        3,
        0.01,
    )
    .unwrap()
    {
        prefilter::StreamPrefilter::Scores(s) => s,
        prefilter::StreamPrefilter::Skip(why) => panic!("wide prefilter skipped: {why}"),
    };
    assert_eq!(
        got35.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want35.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "d = 35 parity mismatch"
    );
}

#[test]
fn bootstrap_compact_features_unions_compact_im_q1_and_init_in_schema_order() {
    let mut available: Vec<String> = vec![
        "extra_not_in_subset".to_string(),
        "q1f_corr2d".to_string(),
        "frag_ref_corr_mean_full".to_string(),
        "im_error_abs".to_string(),
        "rt_error_abs".to_string(),
        "seed_identified".to_string(),
    ];
    if let Some(&q1p) = crate::stages::features::Q1P_FEATURES.first() {
        available.push(q1p.to_string());
    }
    if let Some(&q1d) = crate::stages::features::Q1D_FEATURES.first() {
        available.push(q1d.to_string());
    }
    if let Some(&q1c) = crate::stages::features::Q1C_FEATURES.first() {
        available.push(q1c.to_string());
    }
    if let Some(&q1m) = crate::stages::features::q1m_features(true).first() {
        available.push(q1m.to_string());
    }
    available.push("another_excluded".to_string());

    let got = bootstrap_compact_features(&available).expect("subset is strictly smaller");
    assert_eq!(got.len(), available.len() - 2);
    assert_eq!(got[0], "q1f_corr2d");
    assert_eq!(got[1], "frag_ref_corr_mean_full");
    assert_eq!(got[2], "im_error_abs");
    assert_eq!(got[3], "rt_error_abs");
    assert_eq!(got[4], "seed_identified");
    assert!(!got.iter().any(|c| c == "extra_not_in_subset"));
    assert!(!got.iter().any(|c| c == "another_excluded"));

    // Already at or below the subset -> None.
    assert_eq!(bootstrap_compact_features(&got), None);
    assert_eq!(bootstrap_compact_features(&[]), None);
    assert_eq!(
        bootstrap_compact_features(&["not_in_subset".to_string()]),
        None
    );
}

#[test]
fn compact_metadata_types_and_elution_stream_write_byte_identical_scored_parquet() {
    // KeepMask + compact_in_place + compose_kept.
    let raw_mask: Vec<bool> = (0..200).map(|i| i % 3 != 0 && i != 131).collect();
    let km = KeepMask::from_bools(&raw_mask);
    assert_eq!(km.len(), 200);
    assert_eq!(km.kept(), raw_mask.iter().filter(|&&b| b).count());
    assert_eq!(
        km.count_range(10, 140),
        raw_mask[10..140].iter().filter(|&&b| b).count()
    );
    assert!(!km.all_true_in(0, 200) && !km.all_false_in(0, 200));
    assert!(km.bytes() > 0 && km.bytes() < raw_mask.len());
    let mut vals: Vec<usize> = (0..200).collect();
    meta::compact_in_place(&mut vals, &km);
    let expected_vals: Vec<usize> = (0..200).filter(|&i| raw_mask[i]).collect();
    assert_eq!(vals, expected_vals);

    let keep_rel: Vec<usize> = (0..km.kept()).filter(|k| k % 2 == 0).collect();
    let composed = km.compose_kept(&keep_rel);
    assert_eq!(composed.kept(), keep_rel.len());
    let from_idx = KeepMask::from_kept_indices(200, &[0, 64, 199]);
    assert!(from_idx.get(0) && from_idx.get(64) && from_idx.get(199) && !from_idx.get(65));

    // InternedStr gather & gather_in_place.
    let mut ip = interned_strings(&["sp|P1", "sp|P2", "sp|P1", "sp|P3", "sp|P2"]);
    let ip_g = ip.gather(&[0, 2, 4]);
    assert_eq!(
        ip_g.range(0, 3).collect::<Vec<_>>(),
        vec!["sp|P1", "sp|P1", "sp|P2"]
    );
    ip.gather_in_place(&[0, 2, 4]);
    assert_eq!(ip.ids(), ip_g.ids());
    assert_eq!(ip.values(), ip_g.values());

    // ChargeCol: stays i8 until > 127, then widens cleanly to i32.
    let mut ch = ChargeCol::with_capacity(4);
    ch.push_i32(2);
    ch.push_i32(-3);
    ch.shrink();
    assert_eq!(ch.bytes(), 2);
    ch.push_i32(200);
    assert!(ch.bytes() >= 12);
    let ch_g = ch.gather(&[2, 0]);
    assert_eq!((ch_g.get(0), ch_g.get(1)), (200, 2));

    // PeakRankCol: AllZero -> U8 -> I32.
    let mut pr = PeakRankCol::default();
    pr.push_zeros(5);
    assert_eq!(pr.bytes(), 0);
    pr.push_i32(4);
    assert_eq!(pr.get(4), 0);
    assert_eq!(pr.get(5), 4);
    pr.push_i32(300);
    assert_eq!(pr.to_i32_vec(), vec![0, 0, 0, 0, 0, 4, 300]);
    let pr_g = pr.gather(&[5, 6, 0]);
    assert_eq!(pr_g.to_i32_vec(), vec![4, 300, 0]);

    // SourceRuns: multi-band same source + gather + uniqueness + per_source_q_runs.
    let sr = SourceRuns::from_files(&[5, 5, 6], |k| if k < 2 { 0 } else { 1 }, None);
    assert_eq!(sr.len(), 16);
    assert!(!sr.is_single_source());
    assert_eq!(
        sr.iter_runs().collect::<Vec<_>>(),
        vec![(0, 0, 10), (1, 10, 16)]
    );
    assert_eq!(sr.fill_range(8, 12), vec![0, 0, 1, 1]);
    let sr_g = sr.gather(&[0, 9, 10, 15]);
    assert_eq!(sr_g.to_vec(), vec![0, 0, 1, 1]);
    assert!(meta::every_candidate_is_unique_runs(&sr_g, &[1, 2, 1, 2]));
    assert!(!meta::every_candidate_is_unique_runs(&sr_g, &[1, 1, 1, 2]));
    let sc: Vec<f64> = (0..16).map(|i| (i % 5) as f64 * 0.5).collect();
    let dec: Vec<bool> = (0..16).map(|i| i % 3 == 0).collect();
    let ent = vec![false; 16];
    let real: Vec<bool> = dec.iter().map(|&d| !d).collect();
    let pooled = target_decoy_q_split(&sc, &dec);
    assert_eq!(
        meta::per_source_q_runs(&sr, &sc, &dec, &ent, &real, QMode::Decoy, 1.0, &pooled),
        per_source_q(
            &sr.to_vec(),
            &sc,
            &dec,
            &ent,
            &real,
            QMode::Decoy,
            1.0,
            &pooled
        )
    );

    // ElutionSource::Streamed with prefilter mask + collapse compose_kept writes byte-identical parquet.
    let fa = scratch("elut_a.parquet");
    let fb = scratch("elut_b.parquet");
    let (na, nb) = (120usize, 80usize);
    let all_lo: Vec<f64> = (0..na + nb).map(|i| 1.0 + i as f64 * 0.25).collect();
    let all_hi: Vec<f64> = (0..na + nb).map(|i| 3.0 + i as f64 * 0.25).collect();
    write_table(
        &fa,
        vec![
            Col::F64("elution_lo".into(), all_lo[..na].to_vec()),
            Col::F64("elution_hi".into(), all_hi[..na].to_vec()),
        ],
    )
    .unwrap();
    write_table(
        &fb,
        vec![
            Col::F64("elution_lo".into(), all_lo[na..].to_vec()),
            Col::F64("elution_hi".into(), all_hi[na..].to_vec()),
        ],
    )
    .unwrap();
    let kept_global: Vec<usize> = (0..na + nb).filter(|&i| composed.get(i)).collect();
    let m = kept_global.len();
    let pforms: Vec<String> = (0..m).map(|i| format!("PEPTIDEK{i}")).collect();
    let prots: Vec<String> = (0..m).map(|i| format!("sp|P{:03}|X", i % 7)).collect();
    fn make_cols<'a>(
        m: usize,
        pforms: &[String],
        prots: &[String],
        elution: ElutionSource<'a>,
    ) -> ScoredColumns<'a> {
        ScoredColumns {
            cid: (0..m as u32).collect(),
            pform: StrCol::Interned(interned_strings(pforms)),
            charge: charge_col(&vec![2; m]),
            is_decoy: (0..m).map(|i| i % 4 == 0).collect(),
            protein: interned_strings(prots),
            base: (0..m as u32).map(|i| i / 2).collect(),
            apex_rt: (0..m).map(|i| 2.0 + i as f64).collect(),
            elution,
            scores: (0..m).map(|i| i as f64 * 0.1).collect(),
            psm_q: (0..m).map(|i| (i % 11) as f64 / 11.0).collect(),
            peptide_q: (0..m).map(|i| (i % 7) as f64 / 7.0).collect(),
            pg_q: (0..m).map(|i| (i % 5) as f64 / 5.0).collect(),
            prelim: (0..m).map(|i| i as f64).collect(),
            source: SourceRuns::from_slice(&vec![0u32; m]),
            run_psm_q: (0..m).map(|i| (i % 13) as f64 / 13.0).collect(),
            precursor_q: (0..m).map(|i| (i % 9) as f64 / 9.0).collect(),
            peak_rank: peak_rank_col(&vec![0i32; m]),
        }
    }
    let in_mem = scratch("elut_inmem.parquet");
    let streamed = scratch("elut_streamed.parquet");
    let ref_lo: Vec<f64> = kept_global.iter().map(|&i| all_lo[i]).collect();
    let ref_hi: Vec<f64> = kept_global.iter().map(|&i| all_hi[i]).collect();
    write_scored_table(
        &in_mem,
        make_cols(
            m,
            &pforms,
            &prots,
            ElutionSource::InMemory {
                lo: ref_lo,
                hi: ref_hi,
            },
        ),
    )
    .unwrap();
    let files = [fa, fb];
    write_scored_table(
        &streamed,
        make_cols(
            m,
            &pforms,
            &prots,
            ElutionSource::Streamed {
                competed: &files,
                uncut_rows: na + nb,
                mask: Some(&composed),
            },
        ),
    )
    .unwrap();
    assert_eq!(
        std::fs::read(&in_mem).unwrap(),
        std::fs::read(&streamed).unwrap()
    );
}

#[test]
fn deferred_metadata_and_precursor_mz_stream_preserve_non_finite_tie_break() {
    // Multi-file input with prefilter active: streaming precursor_mz + deferred metadata
    // must preserve exact row indexing and tie-break order.
    let write_two = |tag: &str, nan_feat: Option<usize>, nan_mz: Option<usize>| -> Vec<String> {
        let pa = scratch(&format!("def_{tag}_a.parquet"));
        let pb = scratch(&format!("def_{tag}_b.parquet"));
        let rows = 300usize;
        for (path, lo, hi) in [(&pa, 0usize, 150usize), (&pb, 150usize, rows)] {
            let cols = vec![
                Col::U32("candidate_id".into(), (lo as u32..hi as u32).collect()),
                Col::Str(
                    "label".into(),
                    (lo..hi)
                        .map(|i| if i % 2 == 0 { "target" } else { "decoy" }.to_string())
                        .collect(),
                ),
                Col::U32(
                    "base_peptide_id".into(),
                    (lo..hi).map(|i| (i / 2) as u32).collect(),
                ),
                Col::Str(
                    "peptidoform".into(),
                    (lo..hi).map(|i| format!("PEPTIDEK{i}")).collect(),
                ),
                Col::Str(
                    "protein".into(),
                    (lo..hi).map(|i| format!("sp|P{i:04}|X")).collect(),
                ),
                Col::F64("charge".into(), vec![2.0; hi - lo]),
                Col::F64(
                    "prelim_score".into(),
                    (lo..hi)
                        .map(|i| if i % 2 == 0 { 9.0 } else { 1.0 } + i as f64 * 0.01)
                        .collect(),
                ),
                Col::F64(
                    "precursor_mz".into(),
                    (lo..hi)
                        .map(|i| {
                            if nan_mz == Some(i) {
                                f64::NAN
                            } else {
                                400.0 + i as f64
                            }
                        })
                        .collect(),
                ),
                Col::F64(
                    "apex_rt".into(),
                    (lo..hi).map(|i| 10.0 + i as f64).collect(),
                ),
                Col::F64(
                    "elution_lo".into(),
                    (lo..hi).map(|i| 9.0 + i as f64).collect(),
                ),
                Col::F64(
                    "elution_hi".into(),
                    (lo..hi).map(|i| 11.0 + i as f64).collect(),
                ),
                Col::I32("peak_rank".into(), vec![0; hi - lo]),
                Col::F64(
                    "feat_a".into(),
                    (lo..hi)
                        .map(|i| if i % 2 == 0 { 3.0 } else { 0.5 } + (i % 5) as f64 * 0.01)
                        .collect(),
                ),
                Col::F64(
                    "feat_b".into(),
                    (lo..hi)
                        .map(|i| {
                            if nan_feat == Some(i) {
                                f64::NAN
                            } else {
                                (i % 7) as f64 * 0.25
                            }
                        })
                        .collect(),
                ),
            ];
            let _ = write_table(path, cols).unwrap();
            std::fs::write(
                format!("{path}.schema.json"),
                r#"{"feature_columns":["feat_a","feat_b"],"schema_id":"def-test"}"#,
            )
            .unwrap();
        }
        vec![pa, pb]
    };

    // NaN precursor_mz in file 2 with prefilter disabled vs feature tie in file 2.
    let cfg_nat = RescoreConfig {
        classifier: RescorerKind::NativeTda,
        min_train_decoys: 0,
        prefilter_min_psms: usize::MAX,
        ..Default::default()
    };
    for (tag, nf, nm, expect) in [
        (
            "mz_file2",
            None,
            Some(173),
            "rescore input contains non-finite prelim_score/precursor_mz at flat row 173",
        ),
        (
            "tie_file2",
            Some(180),
            Some(180),
            "rescore input contains non-finite feature 'feat_b' at flat row 180: NaN",
        ),
        (
            "mz_before_feat",
            Some(210),
            Some(160),
            "rescore input contains non-finite prelim_score/precursor_mz at flat row 160",
        ),
    ] {
        let files = write_two(tag, nf, nm);
        let work = scratch(&format!("def_{tag}_work"));
        let out = scratch(&format!("def_{tag}_scored.parquet"));
        let err = run(RescoreParams {
            competed: &files,
            sources: None,
            out: &out,
            work_dir: &work,
            script_dir: "scripts",
            cfg: &cfg_nat,
            config_hash: "test",
            shadow: None,
        })
        .unwrap_err()
        .to_string();
        assert_eq!(err, expect, "{tag}");
    }

    // `load_kept_prelim` matches masked rows identically (NoTrainingSignal reload helper).
    let files = write_two("reload", None, None);
    let bools: Vec<bool> = (0..300).map(|i| i % 5 == 0 || i == 299).collect();
    let km = KeepMask::from_bools(&bools);
    let reloaded = meta::load_kept_prelim(&files, 300, km.kept(), Some(&km)).unwrap();
    let want: Vec<f64> = (0..300)
        .filter(|&i| bools[i])
        .map(|i| if i % 2 == 0 { 9.0 } else { 1.0 } + i as f64 * 0.01)
        .collect();
    assert_eq!(reloaded, want);

    // `few_decoys` path avoids spawning sidecar and produces a scored table cleanly.
    let small = scratch("def_few_decoys.parquet");
    crafted_competed_table(&small, 24);
    let work = scratch("def_few_work");
    let out = scratch("def_few_scored.parquet");
    let cfg_few = RescoreConfig {
        classifier: RescorerKind::NnTorch,
        strict: true,
        python: Some("mumdia-no-such-interpreter-for-this-test".to_string()),
        min_train_decoys: 1000,
        ..Default::default()
    };
    run(RescoreParams {
        competed: &[small],
        sources: None,
        out: &out,
        work_dir: &work,
        script_dir: "scripts",
        cfg: &cfg_few,
        config_hash: "test",
        shadow: None,
    })
    .unwrap();
    assert_eq!(mumdia_io::table::TableFile::open(&out).unwrap().nrows, 24);

    // Empty `n == 0` competed table succeeds cleanly on NativeTda.
    let empty = scratch("def_empty.parquet");
    crafted_competed_table(&empty, 0);
    let work_e = scratch("def_empty_work");
    let out_e = scratch("def_empty_scored.parquet");
    run(RescoreParams {
        competed: &[empty],
        sources: None,
        out: &out_e,
        work_dir: &work_e,
        script_dir: "scripts",
        cfg: &cfg_nat,
        config_hash: "test",
        shadow: None,
    })
    .unwrap();
    assert_eq!(mumdia_io::table::TableFile::open(&out_e).unwrap().nrows, 0);
}

#[test]
fn footer_constant_pruning_skips_finite_constants_and_never_hides_nan_null_or_subnormals() {
    use mumdia_core::config::Handoff;

    let env = |pairs: &'static [(&'static str, &'static str)]| {
        move |k: &str| {
            pairs
                .iter()
                .find(|(name, _)| *name == k)
                .map(|(_, v)| v.to_string())
        }
    };
    assert!(raw_drop_constant_enabled(env(&[])));
    assert!(raw_drop_constant_enabled(env(&[(
        "MUMDIA_NN_DROP_CONSTANT",
        ""
    )])));
    assert!(raw_drop_constant_enabled(env(&[(
        "MUMDIA_NN_DROP_CONSTANT",
        "1"
    )])));
    assert!(raw_drop_constant_enabled(env(&[(
        "MUMDIA_NN_DROP_CONSTANT",
        "2"
    )])));
    assert!(!raw_drop_constant_enabled(env(&[(
        "MUMDIA_NN_DROP_CONSTANT",
        "0"
    )])));
    assert!(!raw_drop_constant_enabled(env(&[(
        "MUMDIA_NN_FEATURES",
        "f0,f1"
    )])));

    let pa = scratch("fc_a.parquet");
    let pb = scratch("fc_b.parquet");
    let n = 16usize;
    let make_file = |path: &str, second: bool| {
        let mut c_nan = vec![0.0f64; n];
        let mut c_null: Vec<Option<f64>> = vec![Some(0.0); n];
        let mut c_inf = vec![0.0f32; n];
        let mut c_sub = vec![0.0f32; n];
        if second {
            c_nan[3] = f64::NAN;
            c_null[5] = None;
            c_inf[7] = f32::INFINITY;
            c_sub[9] = 1e-40_f32;
        }
        write_table(
            path,
            vec![
                Col::F32("c_zero_f32".into(), vec![0.0; n]),
                Col::F64(
                    "c_signed_zero_f64".into(),
                    vec![if second { 0.0 } else { -0.0 }; n],
                ),
                Col::F32("c_val_f32".into(), vec![1.5; n]),
                Col::F32(
                    "c_diff_files".into(),
                    vec![if second { 1.0 } else { 0.0 }; n],
                ),
                Col::F64("c_nan".into(), c_nan),
                Col::OptF64("c_null".into(), c_null),
                Col::F32("c_inf".into(), c_inf),
                Col::F32("c_sub".into(), c_sub),
                Col::F32(
                    "varying".into(),
                    (0..n)
                        .map(|i| i as f32 + if second { 20.0 } else { 0.0 })
                        .collect(),
                ),
            ],
        )
        .unwrap();
    };
    make_file(&pa, false);
    make_file(&pb, true);
    let feat_names: Vec<String> = [
        "c_zero_f32",
        "c_signed_zero_f64",
        "c_val_f32",
        "c_diff_files",
        "c_nan",
        "c_null",
        "c_inf",
        "c_sub",
        "varying",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let (kept, dropped) = footer_constant_columns(&[pa, pb], &feat_names).unwrap();
    assert_eq!(
        dropped,
        vec!["c_zero_f32", "c_signed_zero_f64", "c_val_f32"]
    );
    assert_eq!(
        kept,
        vec![
            "c_diff_files",
            "c_nan",
            "c_null",
            "c_inf",
            "c_sub",
            "varying"
        ]
    );

    // All-constant table keeps all columns.
    let all_c = scratch("fc_all_const.parquet");
    write_table(
        &all_c,
        vec![
            Col::F32("k0".into(), vec![0.0; 8]),
            Col::F64("k1".into(), vec![2.5; 8]),
        ],
    )
    .unwrap();
    let k_names = vec!["k0".to_string(), "k1".to_string()];
    let (k_kept, k_drop) = footer_constant_columns(&[all_c], &k_names).unwrap();
    assert_eq!(k_kept, k_names);
    assert!(k_drop.is_empty());

    // End-to-end: planted NaN and null columns must NOT be pruned and MUST abort Pass 2.
    for (tag, is_null) in [("nan", false), ("null", true)] {
        let p = scratch(&format!("fc_abort_{tag}.parquet"));
        let rows = 12usize;
        let bad_col = if is_null {
            let mut v = vec![Some(0.0f64); rows];
            v[4] = None;
            Col::OptF64("c_bad".into(), v)
        } else {
            let mut v = vec![0.0f64; rows];
            v[4] = f64::NAN;
            Col::F64("c_bad".into(), v)
        };
        write_table(
            &p,
            vec![
                Col::U32("candidate_id".into(), (0..rows as u32).collect()),
                Col::Str(
                    "label".into(),
                    (0..rows)
                        .map(|i| if i % 2 == 0 { "target" } else { "decoy" }.to_string())
                        .collect(),
                ),
                Col::U32(
                    "base_peptide_id".into(),
                    (0..rows as u32).map(|i| i / 2).collect(),
                ),
                Col::Str(
                    "peptidoform".into(),
                    (0..rows).map(|i| format!("P{i}")).collect(),
                ),
                Col::Str(
                    "protein".into(),
                    (0..rows).map(|i| format!("sp|P{i}|X")).collect(),
                ),
                Col::F64("charge".into(), vec![2.0; rows]),
                Col::F64("prelim_score".into(), (0..rows).map(|i| i as f64).collect()),
                Col::F64(
                    "precursor_mz".into(),
                    (0..rows).map(|i| 500.0 + i as f64).collect(),
                ),
                Col::F64(
                    "apex_rt".into(),
                    (0..rows).map(|i| 10.0 + i as f64).collect(),
                ),
                Col::F64(
                    "elution_lo".into(),
                    (0..rows).map(|i| 9.0 + i as f64).collect(),
                ),
                Col::F64(
                    "elution_hi".into(),
                    (0..rows).map(|i| 11.0 + i as f64).collect(),
                ),
                Col::I32("peak_rank".into(), vec![0; rows]),
                Col::F32("c_const".into(), vec![1.0; rows]),
                bad_col,
                Col::F32("c_var".into(), (0..rows).map(|i| i as f32).collect()),
            ],
        )
        .unwrap();
        std::fs::write(
            format!("{p}.schema.json"),
            r#"{"feature_columns":["c_const","c_bad","c_var"],"schema_id":"fc-abort"}"#,
        )
        .unwrap();
        let work = scratch(&format!("fc_abort_{tag}_work"));
        let out = scratch(&format!("fc_abort_{tag}_scored.parquet"));
        let cfg = RescoreConfig {
            classifier: RescorerKind::NnTorch,
            strict: true,
            python: Some("mumdia-no-such-interpreter-for-this-test".to_string()),
            handoff: Handoff::Raw,
            min_train_decoys: 0,
            ..Default::default()
        };
        let err = run(RescoreParams {
            competed: &[p],
            sources: None,
            out: &out,
            work_dir: &work,
            script_dir: "scripts",
            cfg: &cfg,
            config_hash: "test",
            shadow: None,
        })
        .unwrap_err()
        .to_string();
        assert_eq!(
            err, "rescore input contains non-finite feature 'c_bad' at flat row 4: NaN",
            "{tag}"
        );
        no_handoff_rubble(&work);
    }
}

#[test]
fn raw_handoff_v2_omits_unused_columns_and_foldkeys_file() {
    use mumdia_core::config::Handoff;

    let rows = 24usize;
    let competed = scratch("rv2_competed.parquet");
    write_table(
        &competed,
        vec![
            Col::U32("candidate_id".into(), (0..rows as u32).collect()),
            Col::Str(
                "label".into(),
                (0..rows)
                    .map(|i| if i % 2 == 0 { "target" } else { "decoy" }.to_string())
                    .collect(),
            ),
            Col::U32(
                "base_peptide_id".into(),
                (0..rows as u32).map(|i| i / 2).collect(),
            ),
            Col::Str(
                "peptidoform".into(),
                (0..rows).map(|i| format!("PEP{i}")).collect(),
            ),
            Col::Str(
                "protein".into(),
                (0..rows).map(|i| format!("sp|P{i}|X")).collect(),
            ),
            Col::F64("charge".into(), vec![2.0; rows]),
            Col::F64("prelim_score".into(), (0..rows).map(|i| i as f64).collect()),
            Col::F64(
                "precursor_mz".into(),
                (0..rows).map(|i| 400.0 + i as f64).collect(),
            ),
            Col::F64(
                "apex_rt".into(),
                (0..rows).map(|i| 10.0 + i as f64).collect(),
            ),
            Col::F64(
                "elution_lo".into(),
                (0..rows).map(|i| 9.0 + i as f64).collect(),
            ),
            Col::F64(
                "elution_hi".into(),
                (0..rows).map(|i| 11.0 + i as f64).collect(),
            ),
            Col::I32("peak_rank".into(), vec![0; rows]),
            Col::F32(
                "feat_a".into(),
                (0..rows)
                    .map(|i| if i % 2 == 0 { 3.0 } else { 0.5 })
                    .collect(),
            ),
            Col::F32("feat_const".into(), vec![2.5; rows]),
            Col::F32(
                "feat_b".into(),
                (0..rows).map(|i| (i % 7) as f32 * 0.25).collect(),
            ),
        ],
    )
    .unwrap();
    std::fs::write(
        format!("{competed}.schema.json"),
        r#"{"feature_columns":["feat_a","feat_const","feat_b"],"schema_id":"rv2-test"}"#,
    )
    .unwrap();
    let work = scratch("rv2_work");
    let out = scratch("rv2_scored.parquet");
    let cfg = RescoreConfig {
        classifier: RescorerKind::NnTorch,
        strict: true,
        python: Some(
            std::env::current_exe()
                .unwrap()
                .to_string_lossy()
                .into_owned(),
        ),
        handoff: Handoff::Raw,
        min_train_decoys: 0,
        context_cross_charge: false,
        context_cross_mod: false,
        context_local_crowding: false,
        ..Default::default()
    };
    let err = run(RescoreParams {
        competed: &[competed],
        sources: None,
        out: &out,
        work_dir: &work,
        script_dir: "scripts",
        cfg: &cfg,
        config_hash: "test",
        shadow: None,
    })
    .unwrap_err()
    .to_string();
    assert!(err.contains("NnTorch sidecar failed"), "{err}");

    let handoffs = handoffs_in(&work, &out);
    assert_eq!(handoffs.len(), 1);
    let desc: serde_json::Value = mumdia_io::json::read_json(&handoffs[0]).unwrap();
    assert_eq!(desc["version"], 2);
    assert_eq!(desc["features"], json!(["feat_a", "feat_b"]));
    assert_eq!(desc["dropped_constant_cols"], json!(["feat_const"]));
    let dir = std::path::Path::new(&handoffs[0]).parent().unwrap();
    let file = |key: &str| {
        dir.join(desc[key].as_str().unwrap())
            .to_string_lossy()
            .into_owned()
    };
    let (nr, nc, values) = read_npy_f32(&file("features_file"));
    assert_eq!((nr, nc), (rows, 2));
    for i in 0..rows {
        assert_eq!(values[i * 2], if i % 2 == 0 { 3.0f32 } else { 0.5 });
        assert_eq!(values[i * 2 + 1], (i % 7) as f32 * 0.25);
    }
    let (labels, keys) = read_raw_meta_v2(&file("metadata_file"));
    assert_eq!(
        labels,
        (0..rows)
            .map(|i| if i % 2 == 0 { 1i8 } else { -1i8 })
            .collect::<Vec<_>>()
    );
    assert_eq!(keys, (0..rows as u32).map(|i| i / 2).collect::<Vec<_>>());
    let fk_left: Vec<String> = std::fs::read_dir(&work)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".foldkeys.parquet"))
        .collect();
    assert!(fk_left.is_empty(), "unexpected foldkeys files: {fk_left:?}");

    // `write_foldkeys_chunked` matches `write_table` across a chunk seam and at 0 rows.
    let n_fk = HANDOFF_BATCH_ROWS + 7;
    let base: Vec<u32> = (0..n_fk as u32)
        .map(|i| i.wrapping_mul(2654435761))
        .collect();
    let p_chunked = scratch("fk_chunked.parquet");
    let p_ref = scratch("fk_ref.parquet");
    assert_eq!(
        write_foldkeys_chunked(&p_chunked, &base).unwrap(),
        n_fk as u64
    );
    write_table(&p_ref, vec![Col::U32("fold_key".into(), base.clone())]).unwrap();
    let t_chunked = TableFile::open(&p_chunked).unwrap();
    let t_ref = TableFile::open(&p_ref).unwrap();
    assert_eq!(t_chunked.column_names(), t_ref.column_names());
    assert_eq!(
        t_chunked.u32("fold_key").unwrap(),
        t_ref.u32("fold_key").unwrap()
    );
    let p_empty = scratch("fk_empty.parquet");
    assert_eq!(write_foldkeys_chunked(&p_empty, &[]).unwrap(), 0);
    assert_eq!(
        mumdia_io::table::TableFile::open(&p_empty).unwrap().nrows,
        0
    );
}

#[allow(clippy::too_many_arguments)]
fn write_competed_for_t3a4(
    path: &str,
    rows: usize,
    offset: usize,
    nan_feat: Option<usize>,
    nan_mz: Option<usize>,
    bad_label_at: Option<usize>,
    with_entrapment: bool,
    rg_rows: Option<usize>,
) {
    use arrow::array::{
        ArrayRef, Float32Array, Float64Array, Int32Array, StringArray, UInt32Array,
    };
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use std::sync::Arc;

    let schema = Arc::new(Schema::new(vec![
        Field::new("candidate_id", DataType::UInt32, false),
        Field::new("label", DataType::Utf8, false),
        Field::new("base_peptide_id", DataType::UInt32, false),
        Field::new("peptidoform", DataType::Utf8, false),
        Field::new("protein", DataType::Utf8, false),
        Field::new("charge", DataType::Float64, false),
        Field::new("prelim_score", DataType::Float64, false),
        Field::new("precursor_mz", DataType::Float64, false),
        Field::new("apex_rt", DataType::Float64, false),
        Field::new("elution_lo", DataType::Float64, false),
        Field::new("elution_hi", DataType::Float64, false),
        Field::new("peak_rank", DataType::Int32, false),
        Field::new("feat_a", DataType::Float32, false),
        Field::new("feat_b", DataType::Float64, true),
    ]));
    let chunk = rg_rows.unwrap_or(rows.max(1));
    let mut w =
        mumdia_io::table::BatchWriter::with_row_group_rows(path, schema.clone(), chunk).unwrap();
    let mut pos = 0usize;
    while pos < rows {
        let end = (pos + chunk).min(rows);
        let lo = offset + pos;
        let hi = offset + end;
        let cols: Vec<ArrayRef> = vec![
            Arc::new(UInt32Array::from_iter_values(lo as u32..hi as u32)),
            Arc::new(StringArray::from_iter_values((lo..hi).map(|i| {
                if bad_label_at == Some(i) {
                    "bogus"
                } else if i % 2 == 0 {
                    "target"
                } else {
                    "decoy"
                }
            }))),
            Arc::new(UInt32Array::from_iter_values(
                (lo..hi).map(|i| (i / 2) as u32),
            )),
            Arc::new(StringArray::from_iter_values(
                (lo..hi).map(|i| format!("PEPTIDEK{i}")),
            )),
            Arc::new(StringArray::from_iter_values((lo..hi).map(|i| {
                if with_entrapment && i % 6 == 0 {
                    format!("sp|P{i:04}|_HUMAN")
                } else {
                    format!("sp|P{i:04}|_YEAST")
                }
            }))),
            Arc::new(Float64Array::from_iter_values((lo..hi).map(|_| 2.0))),
            Arc::new(Float64Array::from_iter_values((lo..hi).map(|i| {
                (if i % 2 == 0 { 9.0 } else { 1.0 }) + (i as f64) * 0.01
            }))),
            Arc::new(Float64Array::from_iter_values((lo..hi).map(|i| {
                if nan_mz == Some(i) {
                    f64::NAN
                } else {
                    450.0 + i as f64
                }
            }))),
            Arc::new(Float64Array::from_iter_values(
                (lo..hi).map(|i| 10.0 + i as f64),
            )),
            Arc::new(Float64Array::from_iter_values(
                (lo..hi).map(|i| 9.0 + i as f64),
            )),
            Arc::new(Float64Array::from_iter_values(
                (lo..hi).map(|i| 11.0 + i as f64),
            )),
            Arc::new(Int32Array::from_iter_values((lo..hi).map(|_| 0))),
            Arc::new(Float32Array::from_iter_values((lo..hi).map(|i| {
                (if i % 2 == 0 { 3.0f32 } else { 0.5f32 }) + (i % 5) as f32 * 0.01
            }))),
            Arc::new(Float64Array::from(
                (lo..hi)
                    .map(|i| {
                        if nan_feat == Some(i) {
                            None
                        } else {
                            Some((i % 7) as f64 * 0.25)
                        }
                    })
                    .collect::<Vec<_>>(),
            )),
        ];
        w.write(&RecordBatch::try_new(schema.clone(), cols).unwrap())
            .unwrap();
        pos = end;
    }
    w.close().unwrap();
    std::fs::write(
        format!("{path}.schema.json"),
        r#"{"feature_columns":["feat_a","feat_b"],"schema_id":"t3a4-test"}"#,
    )
    .unwrap();
}

#[test]
fn strict_entrapment_streams_handoff_without_matrix_and_respects_worker_schema() {
    use arrow::datatypes::DataType;
    let competed = scratch("rs05_strict_ent.parquet");
    let rows = 240usize;
    write_competed_for_t3a4(&competed, rows, 0, None, None, None, true, None);
    let work = scratch("rs05_strict_work");
    let out = scratch("rs05_strict_scored.parquet");
    let cfg = RescoreConfig {
        classifier: RescorerKind::Entrapment,
        entrapment_marker: Some("_HUMAN".to_string()),
        strict: true,
        python: Some(
            std::env::current_exe()
                .unwrap()
                .to_string_lossy()
                .into_owned(),
        ),
        max_feature_matrix_gib: MemoryBudget::Gib(1e-9),
        min_train_decoys: 0,
        prefilter_min_psms: usize::MAX,
        context_cross_charge: false,
        context_cross_mod: false,
        context_local_crowding: false,
        ..Default::default()
    };
    let err = run(RescoreParams {
        competed: std::slice::from_ref(&competed),
        sources: None,
        out: &out,
        work_dir: &work,
        script_dir: "scripts",
        cfg: &cfg,
        config_hash: "test",
        shadow: None,
    })
    .unwrap_err()
    .to_string();
    assert!(
        !err.contains("max_feature_matrix_gib")
            && (err.contains("entrapment worker exited")
                || err.contains("entrapment GBM sidecar failed")),
        "ceiling must be skipped under strict streaming; got: {err}"
    );
    let ent_files: Vec<String> = std::fs::read_dir(&work)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path().to_string_lossy().into_owned())
        .filter(|p| p.contains("entrapment_in_") && p.ends_with(".parquet"))
        .collect();
    assert_eq!(ent_files.len(), 1);
    let t_stream = TableFile::open(&ent_files[0]).unwrap();
    let sch = t_stream.batches(None, 64).unwrap().schema();
    assert_eq!(
        sch.fields()
            .iter()
            .map(|f| (f.name().as_str(), f.data_type().clone(), f.is_nullable()))
            .collect::<Vec<_>>(),
        vec![
            ("row_id", DataType::UInt32, false),
            ("candidate_id", DataType::UInt32, false),
            ("base_peptide_id", DataType::UInt32, false),
            ("is_entrapment", DataType::Int32, false),
            ("is_decoy", DataType::Int32, false),
            ("feat_a", DataType::Float32, false),
            ("feat_b", DataType::Float32, false),
        ]
    );
    assert_eq!(t_stream.nrows, rows);

    // Values match `EntrapmentHandoffWriter::write_from_matrix` bit-for-bit.
    let feat_names = vec!["feat_a".to_string(), "feat_b".to_string()];
    let (mat, _) =
        load_feature_matrix(std::slice::from_ref(&competed), &feat_names, rows, None).unwrap();
    let cid: Vec<u32> = (0..rows as u32).collect();
    let base: Vec<u32> = (0..rows).map(|i| (i / 2) as u32).collect();
    let is_decoy: Vec<bool> = (0..rows).map(|i| i % 2 == 1).collect();
    let is_ent: Vec<bool> = (0..rows).map(|i| !is_decoy[i] && i % 6 == 0).collect();
    let mat_paths = EntrapmentPaths {
        inp: scratch("rs05_from_matrix.parquet"),
        outp: scratch("rs05_from_matrix_out.parquet"),
    };
    EntrapmentHandoffWriter::write_from_matrix(
        &mat_paths,
        &feat_names,
        &cid,
        &base,
        &is_ent,
        &is_decoy,
        &mat,
    )
    .unwrap();
    let t_mat = TableFile::open(&mat_paths.inp).unwrap();
    assert_eq!(
        t_stream.u32("row_id").unwrap(),
        t_mat.u32("row_id").unwrap()
    );
    assert_eq!(
        t_stream.u32("candidate_id").unwrap(),
        t_mat.u32("candidate_id").unwrap()
    );
    assert_eq!(
        t_stream.u32("base_peptide_id").unwrap(),
        t_mat.u32("base_peptide_id").unwrap()
    );
    assert_eq!(
        t_stream.i32("is_entrapment").unwrap(),
        t_mat.i32("is_entrapment").unwrap()
    );
    assert_eq!(
        t_stream.i32("is_decoy").unwrap(),
        t_mat.i32("is_decoy").unwrap()
    );
    for fname in &feat_names {
        let a = t_stream.f32(fname).unwrap();
        let b = t_mat.f32(fname).unwrap();
        assert_eq!(
            a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{fname}"
        );
    }

    // Verify HANDOFF_ROW_GROUP_ROWS boundary sizing.
    let rg_n = HANDOFF_ROW_GROUP_ROWS + 5;
    let mut big_mat = FeatureMatrix::with_capacity(rg_n, 2);
    for i in 0..rg_n {
        big_mat.push_row(&[i as f32, (i % 7) as f32]);
    }
    let big_mat = big_mat.finish().unwrap();
    let big_paths = EntrapmentPaths {
        inp: scratch("rs05_rg_bounds.parquet"),
        outp: scratch("rs05_rg_bounds_out.parquet"),
    };
    let big_cid: Vec<u32> = (0..rg_n as u32).collect();
    let big_base: Vec<u32> = vec![0; rg_n];
    let big_ent = vec![false; rg_n];
    let big_dec = vec![false; rg_n];
    EntrapmentHandoffWriter::write_from_matrix(
        &big_paths,
        &feat_names,
        &big_cid,
        &big_base,
        &big_ent,
        &big_dec,
        &big_mat,
    )
    .unwrap();
    assert_eq!(
        TableFile::open(&big_paths.inp).unwrap().row_group_rows(),
        vec![HANDOFF_ROW_GROUP_ROWS, 5]
    );

    // Non-spawnable interpreter leaves zero rubble (`EntrapmentGuard`).
    let work_bad = scratch("rs05_bad_interp_work");
    let cfg_bad = RescoreConfig {
        python: Some("mumdia-no-such-python-rs05".to_string()),
        ..cfg.clone()
    };
    let _ = run(RescoreParams {
        competed: std::slice::from_ref(&competed),
        sources: None,
        out: &scratch("rs05_bad_interp_out.parquet"),
        work_dir: &work_bad,
        script_dir: "scripts",
        cfg: &cfg_bad,
        config_hash: "test",
        shadow: None,
    })
    .unwrap_err();
    let left_bad: Vec<_> = std::fs::read_dir(&work_bad)
        .unwrap()
        .filter_map(|e| e.ok())
        .collect();
    assert!(left_bad.is_empty(), "leftover handoff files: {left_bad:?}");

    // Non-finite feature aborts early with exact `bail_non_finite` message and zero rubble.
    let bad_competed = scratch("rs05_nan_feat.parquet");
    write_competed_for_t3a4(&bad_competed, 60, 0, Some(17), None, None, true, None);
    let work_nan = scratch("rs05_nan_work");
    let err_nan = run(RescoreParams {
        competed: std::slice::from_ref(&bad_competed),
        sources: None,
        out: &scratch("rs05_nan_out.parquet"),
        work_dir: &work_nan,
        script_dir: "scripts",
        cfg: &cfg,
        config_hash: "test",
        shadow: None,
    })
    .unwrap_err()
    .to_string();
    assert_eq!(
        err_nan,
        "rescore input contains non-finite feature 'feat_b' at flat row 17: NaN"
    );
    let left_nan: Vec<_> = std::fs::read_dir(&work_nan)
        .unwrap()
        .filter_map(|e| e.ok())
        .collect();
    assert!(left_nan.is_empty(), "leftover handoff files: {left_nan:?}");
}

#[test]
fn non_strict_entrapment_drops_matrix_before_spawn_and_reloads_on_fallback() {
    let competed = scratch("rs05_nonstrict.parquet");
    write_competed_for_t3a4(&competed, 300, 0, None, None, None, true, None);
    for (tag, prefilter_min_psms) in [("no_pf", usize::MAX), ("with_pf", 100usize)] {
        let out_ref = scratch(&format!("rs05_ref_{tag}.parquet"));
        let out_fb = scratch(&format!("rs05_fb_{tag}.parquet"));
        let work_ref = scratch(&format!("rs05_wref_{tag}"));
        let work_fb = scratch(&format!("rs05_wfb_{tag}"));
        let cfg_ref = RescoreConfig {
            classifier: RescorerKind::Entrapment,
            entrapment_marker: Some("_HUMAN".to_string()),
            strict: false,
            python: None,
            min_train_decoys: 0,
            prefilter_min_psms,
            prefilter_keep_decoys: if prefilter_min_psms < 1000 { 0.8 } else { 0.0 },
            prefilter_features: Some(vec!["feat_a".to_string(), "feat_b".to_string()]),
            ..Default::default()
        };
        let cfg_fb = RescoreConfig {
            python: Some("mumdia-no-such-python-rs05".to_string()),
            ..cfg_ref.clone()
        };
        run(RescoreParams {
            competed: std::slice::from_ref(&competed),
            sources: None,
            out: &out_ref,
            work_dir: &work_ref,
            script_dir: "scripts",
            cfg: &cfg_ref,
            config_hash: "test",
            shadow: None,
        })
        .unwrap();
        run(RescoreParams {
            competed: std::slice::from_ref(&competed),
            sources: None,
            out: &out_fb,
            work_dir: &work_fb,
            script_dir: "scripts",
            cfg: &cfg_fb,
            config_hash: "test",
            shadow: None,
        })
        .unwrap();
        assert_eq!(
            std::fs::read(&out_ref).unwrap(),
            std::fs::read(&out_fb).unwrap(),
            "{tag}: non-strict entrapment reload must match python=None byte-for-byte"
        );
        let left_fb: Vec<_> = std::fs::read_dir(&work_fb)
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert!(
            left_fb.is_empty(),
            "{tag}: leftover handoff files: {left_fb:?}"
        );
    }
}

#[test]
fn masked_feature_stream_skips_all_false_files_and_row_groups_without_filter_batch() {
    // 3 files: file 0 (3 RGs, middle RG all-false), file 1 (all-false), file 2 (partial,
    // nulls in F64 column), plus a batch > 65,536 rows exercising u32 keep_idx.
    let f0 = scratch("rs11_f0.parquet");
    let f1 = scratch("rs11_f1.parquet");
    let f2 = scratch("rs11_f2.parquet");
    write_competed_for_t3a4(&f0, 30, 0, None, None, None, false, Some(10));
    write_competed_for_t3a4(&f1, 20, 30, None, None, None, false, Some(10));
    write_competed_for_t3a4(&f2, 25, 50, Some(57), None, None, false, Some(10));
    let total = 75usize;
    let mut bools = vec![false; total];
    // File 0 RG 0 (0..10): partial. RG 1 (10..20): all-false. RG 2 (20..30): all-true.
    bools[0] = true;
    bools[3] = true;
    bools[9] = true;
    for b in &mut bools[20..30] {
        *b = true;
    }
    // File 1 (30..50): all-false.
    // File 2 (50..75): partial, deliberately drops row 57 (null -> NaN).
    for (i, b) in bools.iter_mut().enumerate().take(total).skip(50) {
        *b = i != 57 && i % 2 == 0;
    }
    let km = KeepMask::from_bools(&bools);
    let tables = [
        TableFile::open(&f0).unwrap(),
        TableFile::open(&f1).unwrap(),
        TableFile::open(&f2).unwrap(),
    ];
    let feat_names = vec!["feat_a".to_string(), "feat_b".to_string()];
    let (mat_masked, _) = load_feature_matrix_with_open(
        &tables,
        &feat_names,
        km.kept(),
        Some(MaskRef::Bits(&km)),
        LoadNonFinite::Record,
    )
    .unwrap();
    let (mat_full, _) =
        load_feature_matrix_with_open(&tables, &feat_names, total, None, LoadNonFinite::Record)
            .unwrap();
    let kept_rows: Vec<usize> = (0..total).filter(|&i| bools[i]).collect();
    assert_eq!(mat_masked.rows(), kept_rows.len());
    for (w, &r) in kept_rows.iter().enumerate() {
        assert_eq!(mat_masked.row(w), mat_full.row(r), "row {w} <- {r}");
    }

    // Double-buffered RawHandoff + ParquetHandoff match across 1/2/4/8 threads.
    let is_decoy: Vec<bool> = kept_rows.iter().map(|&r| r % 2 == 1).collect();
    let fold_key: Vec<u32> = kept_rows.iter().map(|&r| (r / 2) as u32).collect();
    let write_raw_with_threads = |threads: usize, tag: &str| -> (Vec<u8>, serde_json::Value) {
        let paths = SidecarPaths {
            handoff: scratch(&format!("rs11_raw_{tag}.features.raw.json")),
            out: String::new(),
            foldkeys: String::new(),
            kind: HandoffKind::Raw,
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let mut w = HandoffWriter::new(
                &paths,
                &feat_names,
                HandoffMeta::Raw {
                    is_decoy: &is_decoy,
                    fold_key: &fold_key,
                    dropped_constant_cols: &[],
                },
            )
            .unwrap();
            for_each_feature_batch_open_with(
                &tables,
                &feat_names,
                &mumdia_io::table::ScanOptions::default(),
                |_| 7,
                Some(MaskRef::Bits(&km)),
                |b| w.push_batch_validated(b, None, &feat_names),
            )
            .unwrap();
            w.finish().unwrap();
        });
        let (npy, _) = paths.raw_files().unwrap();
        (
            std::fs::read(npy).unwrap(),
            mumdia_io::json::read_json(&paths.handoff).unwrap(),
        )
    };
    let (raw_ref, desc_ref) = write_raw_with_threads(1, "t1");
    for threads in [2usize, 4, 8] {
        let (raw_got, desc_got) = write_raw_with_threads(threads, &format!("t{threads}"));
        assert_eq!(raw_got, raw_ref, "threads={threads}");
        assert_eq!(desc_got["min"], desc_ref["min"], "threads={threads}");
        assert_eq!(desc_got["max"], desc_ref["max"], "threads={threads}");
    }
    let (_, _, vals) = read_npy_f32(&scratch("rs11_raw_t1.features.f32.npy"));
    for (w, &r) in kept_rows.iter().enumerate() {
        assert_eq!(vals[w * 2], mat_full.row(r)[0]);
        assert_eq!(vals[w * 2 + 1], mat_full.row(r)[1]);
    }

    // ParquetHandoff matches masked rows.
    let pf_path = SidecarPaths {
        handoff: scratch("rs11_pq.features.parquet"),
        out: String::new(),
        foldkeys: String::new(),
        kind: HandoffKind::Parquet,
    };
    let pepts = vec!["PEPT"; kept_rows.len()];
    let prots = vec!["P1"; kept_rows.len()];
    let mzs = vec![400.0; kept_rows.len()];
    let pform_col = StrCol::Flat(flat(&pepts));
    let prot_col = StrCol::Flat(flat(&prots));
    let mut pw = HandoffWriter::new(
        &pf_path,
        &feat_names,
        HandoffMeta::Pin {
            is_decoy: &is_decoy,
            pform: &pform_col,
            protein: &prot_col,
            mz: &mzs,
        },
    )
    .unwrap();
    for_each_feature_batch_open(&tables, &feat_names, Some(MaskRef::Bits(&km)), |b| {
        pw.push_batch_validated(b, None, &feat_names)
    })
    .unwrap();
    pw.finish().unwrap();
    let t_pq = TableFile::open(&pf_path.handoff).unwrap();
    assert_eq!(t_pq.nrows, kept_rows.len());
    assert_eq!(
        t_pq.f32("feat_a").unwrap(),
        kept_rows
            .iter()
            .map(|&r| mat_full.row(r)[0])
            .collect::<Vec<_>>()
    );

    // > 65,536-row batch verifies u32 keep_idx beyond u16::MAX.
    let big_f = scratch("rs11_big.parquet");
    let big_n = 70_000usize;
    write_table(
        &big_f,
        vec![Col::F32(
            "feat_a".into(),
            (0..big_n).map(|i| i as f32).collect(),
        )],
    )
    .unwrap();
    let big_km = KeepMask::from_predicate_par(big_n, |i| i == 0 || i == 66_000 || i == 69_999);
    let big_t = [TableFile::open(&big_f).unwrap()];
    let mut got_big = Vec::new();
    for_each_feature_batch_open_with(
        &big_t,
        &["feat_a".to_string()],
        &mumdia_io::table::ScanOptions::default(),
        |_| big_n,
        Some(MaskRef::Bits(&big_km)),
        |b| {
            for k in 0..b.rows {
                got_big.push(b.value(0, k));
            }
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(got_big, vec![0.0f32, 66_000.0, 69_999.0]);

    // Windows handle-release check: `RawHandoff::drop` joins writer thread before `discard`.
    let abort_paths = SidecarPaths {
        handoff: scratch("rs11_abort.features.raw.json"),
        out: String::new(),
        foldkeys: String::new(),
        kind: HandoffKind::Raw,
    };
    let (abort_npy, _) = abort_paths.raw_files().unwrap();
    let dec_all = vec![false; total];
    let fk_all = vec![0u32; total];
    {
        let mut w = HandoffWriter::new(
            &abort_paths,
            &feat_names,
            HandoffMeta::Raw {
                is_decoy: &dec_all,
                fold_key: &fk_all,
                dropped_constant_cols: &[],
            },
        )
        .unwrap();
        let err = for_each_feature_batch_open(&tables, &feat_names, None, |b| {
            w.push_batch_validated(b, None, &feat_names)
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("flat row 57"), "{err}");
    }
    abort_paths.discard();
    assert!(
        !std::path::Path::new(&abort_npy).exists(),
        "RawHandoff::drop must join writer thread before remove_file"
    );
}

#[test]
fn pass1a_fused_scan_preserves_mz_finiteness_with_and_without_prefilter() {
    // Dropped row with NaN precursor_mz under prefilter -> succeeds.
    // Row 395 is a decoy with minimal `feat_a` (0.50) and highest row index in its tied
    // block, so `keep_decoys = 0.5` on `feat_a` deterministically drops it.
    let pf_drop = scratch("rs12_pf_drop.parquet");
    write_competed_for_t3a4(&pf_drop, 400, 0, None, Some(395), None, false, None);
    let cfg_pf = RescoreConfig {
        classifier: RescorerKind::NativeTda,
        min_train_decoys: 0,
        prefilter_min_psms: 100,
        prefilter_keep_decoys: 0.5,
        prefilter_features: Some(vec!["feat_a".to_string()]),
        context_cross_charge: false,
        context_cross_mod: false,
        context_local_crowding: false,
        ..Default::default()
    };
    run(RescoreParams {
        competed: std::slice::from_ref(&pf_drop),
        sources: None,
        out: &scratch("rs12_pf_drop_out.parquet"),
        work_dir: &scratch("rs12_pf_drop_work"),
        script_dir: "scripts",
        cfg: &cfg_pf,
        config_hash: "test",
        shadow: None,
    })
    .unwrap();

    // Kept row with NaN precursor_mz under prefilter -> exact kept row index.
    let pf_kept = scratch("rs12_pf_kept.parquet");
    write_competed_for_t3a4(&pf_kept, 400, 0, None, Some(0), None, false, None);
    let err_kept = run(RescoreParams {
        competed: std::slice::from_ref(&pf_kept),
        sources: None,
        out: &scratch("rs12_pf_kept_out.parquet"),
        work_dir: &scratch("rs12_pf_kept_work"),
        script_dir: "scripts",
        cfg: &cfg_pf,
        config_hash: "test",
        shadow: None,
    })
    .unwrap_err()
    .to_string();
    assert_eq!(
        err_kept,
        "rescore input contains non-finite prelim_score/precursor_mz at flat row 0"
    );

    // Prefilter off: aborts with exact flat row index (zero second scan).
    let no_pf = scratch("rs12_no_pf.parquet");
    write_competed_for_t3a4(&no_pf, 100, 0, None, Some(42), None, false, None);
    let cfg_nat = RescoreConfig {
        classifier: RescorerKind::NativeTda,
        min_train_decoys: 0,
        prefilter_min_psms: usize::MAX,
        ..Default::default()
    };
    let err_no_pf = run(RescoreParams {
        competed: std::slice::from_ref(&no_pf),
        sources: None,
        out: &scratch("rs12_no_pf_out.parquet"),
        work_dir: &scratch("rs12_no_pf_work"),
        script_dir: "scripts",
        cfg: &cfg_nat,
        config_hash: "test",
        shadow: None,
    })
    .unwrap_err()
    .to_string();
    assert_eq!(
        err_no_pf,
        "rescore input contains non-finite prelim_score/precursor_mz at flat row 42"
    );

    // Unknown label still takes precedence over NaN precursor_mz.
    let bad_lab = scratch("rs12_bad_lab.parquet");
    write_competed_for_t3a4(&bad_lab, 100, 0, None, Some(5), Some(80), false, None);
    let err_lab = run(RescoreParams {
        competed: std::slice::from_ref(&bad_lab),
        sources: None,
        out: &scratch("rs12_bad_lab_out.parquet"),
        work_dir: &scratch("rs12_bad_lab_work"),
        script_dir: "scripts",
        cfg: &cfg_nat,
        config_hash: "test",
        shadow: None,
    })
    .unwrap_err()
    .to_string();
    assert!(err_lab.contains("unknown PSM label \"bogus\""), "{err_lab}");
}

#[test]
fn shadow_demote_unique_fast_path_and_duplicate_path_match_grouped_q() {
    let cases: &[(&str, Vec<u32>, Vec<u32>)] = &[
        (
            "unique_dense",
            vec![0, 0, 1, 1, 2, 2],
            vec![0, 1, 0, 1, 2, 3],
        ),
        ("dup_dense", vec![0, 0, 0, 1, 1, 1], vec![0, 0, 1, 1, 2, 2]),
        (
            "unique_sparse",
            vec![0, 0, 1, 1, 2, 2],
            vec![1 << 29, 5, 1 << 29, 6, 7, 8],
        ),
        (
            "dup_sparse",
            vec![0, 0, 0, 1, 1, 1],
            vec![1 << 29, 1 << 29, 5, 6, 6, 7],
        ),
        (
            "non_mono_unique",
            vec![1, 0, 1, 0, 2, 0],
            vec![0, 0, 1, 1, 0, 2],
        ),
        (
            "non_mono_dup",
            vec![1, 0, 1, 0, 1, 0],
            vec![0, 0, 0, 1, 1, 1],
        ),
    ];
    let scores = [5.0, 4.0, 4.0, 3.0, 2.0, 1.0];
    let is_decoy = [false, true, false, true, false, true];
    let is_ent = [false, false, true, false, false, false];
    let is_real = [true, false, false, false, true, false];
    for (name, source, prec) in cases {
        let mut interner: HashMap<(u32, u32), u32> = HashMap::new();
        let rp: Vec<u32> = source
            .iter()
            .zip(prec)
            .map(|(&s, &p)| {
                let next = interner.len() as u32;
                *interner.entry((s, p)).or_insert(next)
            })
            .collect();
        for qmode in [QMode::Decoy, QMode::Entrapment] {
            let want = grouped_q_hashed(&rp, &scores, &is_decoy, &is_ent, &is_real, qmode, 1.5);
            let got = shadow_first_pass_q(
                source, prec, &scores, &is_decoy, &is_ent, &is_real, qmode, 1.5,
            );
            let want_acc: Vec<bool> = (0..scores.len())
                .map(|i| !is_decoy[i] && want[i] <= 0.01)
                .collect();
            let got_acc: Vec<bool> = (0..scores.len())
                .map(|i| !is_decoy[i] && got[i] <= 0.01)
                .collect();
            assert_eq!(got_acc, want_acc, "{name} {qmode:?}");
            for i in 0..scores.len() {
                if qmode == QMode::Decoy || !is_decoy[i] {
                    assert_eq!(
                        got[i].to_bits(),
                        want[i].to_bits(),
                        "{name} {qmode:?} i={i}"
                    );
                }
            }
        }
    }
}

#[test]
fn grouped_q_compact_best_row_handles_nan_neg_inf_signed_zero_and_ties() {
    let keys = vec![0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4];
    let scores = vec![
        f64::NAN,
        f64::NEG_INFINITY,
        f64::NAN,
        1.0,
        f64::NAN,
        f64::NEG_INFINITY,
        f64::NAN,
        0.0,
        -0.0,
        -0.0,
        0.0,
    ];
    let is_decoy = vec![
        false, true, false, false, true, false, true, false, true, false, true,
    ];
    let is_ent = vec![
        false, false, false, false, false, false, false, false, false, false, false,
    ];
    let is_real: Vec<bool> = is_decoy.iter().map(|&d| !d).collect();
    let want_d = grouped_q_hashed(
        &keys,
        &scores,
        &is_decoy,
        &is_ent,
        &is_real,
        QMode::Decoy,
        1.0,
    );
    // In QMode::Decoy, empty entrapment slices must never be indexed.
    let got_d = grouped_q(&keys, &scores, &is_decoy, &[], &[], QMode::Decoy, 1.0);
    assert_eq!(
        got_d.iter().map(|q| q.to_bits()).collect::<Vec<_>>(),
        want_d.iter().map(|q| q.to_bits()).collect::<Vec<_>>()
    );
    let is_ent2 = vec![
        false, false, true, false, false, false, false, false, false, true, false,
    ];
    let is_real2: Vec<bool> = (0..keys.len())
        .map(|i| !is_decoy[i] && !is_ent2[i])
        .collect();
    let want_e = grouped_q_hashed(
        &keys,
        &scores,
        &is_decoy,
        &is_ent2,
        &is_real2,
        QMode::Entrapment,
        2.0,
    );
    let got_e = grouped_q(
        &keys,
        &scores,
        &is_decoy,
        &is_ent2,
        &is_real2,
        QMode::Entrapment,
        2.0,
    );
    assert_eq!(
        got_e.iter().map(|q| q.to_bits()).collect::<Vec<_>>(),
        want_e.iter().map(|q| q.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn fused_1pct_counts_match_count_distinct_in_decoy_and_entrapment_modes() {
    let n = 60usize;
    let base: Vec<u32> = (0..n).map(|i| (i / 2) as u32).collect();
    let prot_ids: Vec<u32> = (0..n).map(|i| (i / 3) as u32).collect();
    let prec_strs: Vec<String> = (0..n).map(|i| format!("PEP{}", i / 2)).collect();
    let mut ch = ChargeCol::with_capacity(n);
    for i in 0..n {
        ch.push_i32(if i % 5 == 0 { -2 } else { 2 + (i % 3) as i32 });
    }
    let flat_id = build_precursor_id(&StrCol::Flat(flat(&prec_strs)), &ch);
    let int_id = build_precursor_id(&StrCol::Interned(interned_strings(&prec_strs)), &ch);
    assert_eq!(flat_id, int_id);

    let scores: Vec<f64> = (0..n)
        .map(|i| {
            if i % 4 == 0 {
                0.1
            } else {
                10.0 + (i % 7) as f64
            }
        })
        .collect();
    let is_decoy: Vec<bool> = (0..n).map(|i| i % 4 == 0).collect();
    let is_ent: Vec<bool> = (0..n).map(|i| !is_decoy[i] && i % 6 == 1).collect();
    let is_real: Vec<bool> = (0..n).map(|i| !is_decoy[i] && !is_ent[i]).collect();

    let count_distinct_ref = |keys: &[u32], pass: &dyn Fn(usize) -> bool| -> usize {
        (0..keys.len())
            .filter(|&i| pass(i))
            .map(|i| keys[i])
            .collect::<std::collections::HashSet<u32>>()
            .len()
    };
    for qmode in [QMode::Decoy, QMode::Entrapment] {
        let (e_slice, r_slice): (&[bool], &[bool]) = if qmode == QMode::Decoy {
            (&[], &[])
        } else {
            (&is_ent, &is_real)
        };
        let psm_q = match qmode {
            QMode::Decoy => target_decoy_q_split(&scores, &is_decoy),
            QMode::Entrapment => entrapment_q(&scores, e_slice, r_slice, 1.0),
        };
        let pep_q = grouped_q(&base, &scores, &is_decoy, e_slice, r_slice, qmode, 1.0);
        let pg_q = grouped_q(&prot_ids, &scores, &is_decoy, e_slice, r_slice, qmode, 1.0);
        let pr_q = grouped_q(&flat_id, &scores, &is_decoy, e_slice, r_slice, qmode, 1.0);
        let rep = |i: usize| match qmode {
            QMode::Decoy => !is_decoy[i],
            QMode::Entrapment => is_real[i],
        };
        let want = (
            (0..n).filter(|&i| rep(i) && psm_q[i] <= 0.01).count(),
            count_distinct_ref(&base, &|i| rep(i) && pep_q[i] <= 0.01),
            count_distinct_ref(&prot_ids, &|i| rep(i) && pg_q[i] <= 0.01),
            count_distinct_ref(&flat_id, &|i| rep(i) && pr_q[i] <= 0.01),
            if qmode == QMode::Entrapment {
                count_distinct_ref(&base, &|i| is_ent[i] && pep_q[i] <= 0.01)
            } else {
                0
            },
        );
        for threads in [1usize, 2, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let got = pool.install(|| {
                fused_1pct_counts(
                    qmode, &is_decoy, e_slice, r_slice, &psm_q, &pep_q, &pg_q, &pr_q,
                )
            });
            assert_eq!(got, want, "{qmode:?} threads={threads}");
        }
    }
}

#[test]
fn per_run_collapse_and_inplace_compaction_match_global_hashmap() {
    // Run 0 (len 6): direct path (max_cid = 2).
    // Run 1 (len 4): sparse FastMap path (cid includes u32::MAX - 1).
    let file_rows = [6usize, 4usize];
    let source = SourceRuns::from_files(&file_rows, |k| k as u32, None);
    let cid = vec![
        1u32,
        1,
        2,
        2,
        1,
        0,
        u32::MAX - 1,
        u32::MAX - 1,
        50_000,
        50_000,
    ];
    let scores = vec![3.0, 3.0, 5.0, 4.0, 3.0, 1.0, 2.0, 2.0, 7.0, 7.0];
    let mut pr = PeakRankCol::default();
    for v in [2, 1, 0, 0, 1, 0, 300, 0, 1, 1] {
        pr.push_i32(v);
    }
    let mut best: HashMap<(u32, u32), usize> = HashMap::new();
    for (s, lo, hi) in source.iter_runs() {
        for i in lo..hi {
            let key = (s, cid[i]);
            match best.get(&key) {
                Some(&j) => {
                    if scores[i] > scores[j]
                        || (scores[i] == scores[j] && (pr.get(i), i) < (pr.get(j), j))
                    {
                        best.insert(key, i);
                    }
                }
                None => {
                    best.insert(key, i);
                }
            }
        }
    }
    let mut want_keep: Vec<usize> = best.into_values().collect();
    want_keep.sort_unstable();
    let got_keep = collapse_best_peaks(&source, &cid, &scores, &pr).unwrap();
    assert_eq!(
        got_keep.iter().map(|&r| r as usize).collect::<Vec<_>>(),
        want_keep
    );

    // Verify in-place compaction on every compact column type.
    let strs: Vec<String> = (0..10)
        .map(|i| format!("PEP_{i}_{}", "X".repeat(i)))
        .collect();
    let mut flat_col = flat(&strs);
    let flat_want = flat_col.gather(&want_keep);
    flat_col.compact_in_place(&got_keep);
    assert_eq!(
        flat_col.iter().collect::<Vec<_>>(),
        flat_want.iter().collect::<Vec<_>>()
    );
    let mut interned = interned_strings(&strs);
    let interned_want = interned.gather(&want_keep);
    interned.compact_in_place(&got_keep);
    assert_eq!(interned.ids(), interned_want.ids());
    assert_eq!(interned.values(), interned_want.values());

    let mut ch_i8 = ChargeCol::with_capacity(10);
    let mut ch_i32 = ChargeCol::with_capacity(10);
    for i in 0..10 {
        ch_i8.push_i32(i - 3);
        ch_i32.push_i32(if i == 0 { 200 } else { i });
    }
    let ch_i8_w = ch_i8.gather(&want_keep);
    let ch_i32_w = ch_i32.gather(&want_keep);
    ch_i8.compact_in_place(&got_keep);
    ch_i32.compact_in_place(&got_keep);
    for k in 0..got_keep.len() {
        assert_eq!(ch_i8.get(k), ch_i8_w.get(k));
        assert_eq!(ch_i32.get(k), ch_i32_w.get(k));
    }

    let mut pr_zero = PeakRankCol::default();
    pr_zero.push_zeros(10);
    pr_zero.compact_in_place(&got_keep);
    assert_eq!(pr_zero.len(), got_keep.len());
    let mut pr_u8 = PeakRankCol::default();
    for i in 0..10 {
        pr_u8.push_i32(i);
    }
    let pr_u8_w = pr_u8.gather(&want_keep);
    pr_u8.compact_in_place(&got_keep);
    assert_eq!(pr_u8.to_i32_vec(), pr_u8_w.to_i32_vec());
    let pr_i32_w = pr.gather(&want_keep);
    pr.compact_in_place(&got_keep);
    assert_eq!(pr.to_i32_vec(), pr_i32_w.to_i32_vec());

    assert_eq!(source.gather_u32(&got_keep), source.gather(&want_keep));
    assert_eq!(
        KeepMask::from_kept_u32(10, &got_keep),
        KeepMask::from_kept_indices(10, &want_keep)
    );
    let pre = KeepMask::from_bools(&[
        true, false, true, true, true, true, true, true, true, true, true, true,
    ]);
    let pre_keep_u32: Vec<u32> = vec![0, 2, 5, 9];
    let pre_keep_usize: Vec<usize> = pre_keep_u32.iter().map(|&x| x as usize).collect();
    assert_eq!(
        pre.compose_kept_u32(&pre_keep_u32),
        pre.compose_kept(&pre_keep_usize)
    );

    // `every_candidate_is_unique_runs` sparse-word clear across many small runs + huge sparse IDs.
    let many_runs = SourceRuns::from_files(&[3; 12], |k| k as u32, None);
    let many_cids: Vec<u32> = (0..12u32)
        .flat_map(|r| [r * 100, r * 100 + 1, 200_000])
        .collect();
    assert!(meta::every_candidate_is_unique_runs(&many_runs, &many_cids));
    let mut dup_cids = many_cids.clone();
    dup_cids[34] = 200_000;
    assert!(!meta::every_candidate_is_unique_runs(&many_runs, &dup_cids));
    let dec_runs = SourceRuns::from_files(&[2, 2], |k| if k == 0 { 1 } else { 0 }, None);
    assert!(!meta::every_candidate_is_unique_runs(
        &dec_runs,
        &[1, 2, 3, 4]
    ));
    let big_runs = SourceRuns::from_files(&[2, 2], |k| k as u32, None);
    assert!(meta::every_candidate_is_unique_runs(
        &big_runs,
        &[u32::MAX, 5, u32::MAX, 6]
    ));
    assert!(!meta::every_candidate_is_unique_runs(
        &big_runs,
        &[u32::MAX, 5, u32::MAX, u32::MAX]
    ));
}

#[test]
fn keep_mask_compose_kept_mask_matches_naive() {
    for len in [0usize, 1, 7, 63, 64, 65, 130] {
        let outer_bools: Vec<bool> = (0..len).map(|i| (i * 3 + 1) % 5 != 0).collect();
        let outer = KeepMask::from_bools(&outer_bools);
        let sub_bools: Vec<bool> = (0..outer.kept()).map(|i| (i * 7 + 2) % 3 != 0).collect();
        let sub = KeepMask::from_bools(&sub_bools);
        let got = outer.compose_kept_mask(&sub);

        let mut want_bools = vec![false; len];
        let mut si = 0usize;
        for (i, &keep) in outer_bools.iter().enumerate() {
            if keep {
                want_bools[i] = sub_bools[si];
                si += 1;
            }
        }
        let want = KeepMask::from_bools(&want_bools);
        assert_eq!(got, want, "len={len}");
        assert_eq!(got.kept(), want.kept(), "len={len}");
    }
}

#[test]
fn competed_drops_length_mismatch_bails() {
    let comp = scratch("lpl27_mismatch.parquet");
    write_competed_for_t3a4(&comp, 40, 0, None, None, None, false, None);
    let out = scratch("lpl27_mismatch_out.parquet");
    let work = scratch("lpl27_mismatch_work");
    let cfg = RescoreConfig {
        classifier: RescorerKind::NativeTda,
        min_train_decoys: 0,
        prefilter_min_psms: usize::MAX,
        ..Default::default()
    };
    let bad_drops = vec![Vec::new(), Vec::new()];
    let err = run_hashed_with_drops(
        RescoreParams {
            competed: std::slice::from_ref(&comp),
            sources: None,
            out: &out,
            work_dir: &work,
            script_dir: "scripts",
            cfg: &cfg,
            config_hash: "test",
            shadow: None,
        },
        Some(&bad_drops),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("competed_drops"), "{err}");
    let _ = std::fs::remove_file(&comp);
    let _ = std::fs::remove_file(format!("{comp}.schema.json"));
}

#[test]
fn overlapping_band_competed_tables_with_drops_match_pooled_bytes() {
    use arrow::array::{
        ArrayRef, Float32Array, Float64Array, Int32Array, StringArray, UInt32Array,
    };
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use std::sync::Arc;

    #[derive(Clone)]
    struct Row {
        cid: u32,
        is_decoy: bool,
        base: u32,
        prelim: f64,
        mz: f64,
        rt: f64,
        peak_rank: i32,
        fa: f32,
        fb: f64,
    }
    let mk_row = |cid: u32, prelim: f64, peak_rank: i32, marker: f64| -> Row {
        let is_decoy = cid % 2 == 1;
        Row {
            cid,
            is_decoy,
            base: cid / 2,
            prelim,
            mz: 400.0 + cid as f64 * 0.5 + marker,
            rt: 10.0 + (cid % 50) as f64 + marker,
            peak_rank,
            fa: if is_decoy { 0.4 } else { 3.0 } + (cid % 11) as f32 * 0.05 + marker as f32,
            fb: (cid % 13) as f64 * 0.25 + marker,
        }
    };
    let write_rows = |path: &str, rows: &[Row]| {
        let mut fields = vec![
            Field::new("candidate_id", DataType::UInt32, false),
            Field::new("label", DataType::Utf8, false),
            Field::new("base_peptide_id", DataType::UInt32, false),
            Field::new("peptidoform", DataType::Utf8, false),
            Field::new("protein", DataType::Utf8, false),
            Field::new("charge", DataType::Float64, false),
            Field::new("prelim_score", DataType::Float64, false),
            Field::new("precursor_mz", DataType::Float64, false),
            Field::new("apex_rt", DataType::Float64, false),
            Field::new("elution_lo", DataType::Float64, false),
            Field::new("elution_hi", DataType::Float64, false),
            Field::new("peak_rank", DataType::Int32, false),
            Field::new("feat_a", DataType::Float32, false),
            Field::new("feat_b", DataType::Float64, true),
        ];
        // The columns the contextual families read, so a drop that is not applied to them
        // moves the scores.
        let helpers = [
            "frag_cosine",
            "frag_corr",
            "log_apex_intensity",
            "rt_error_signed",
            "rt_error_abs",
            "im_error_abs",
        ];
        fields.extend(helpers.map(|h| Field::new(h, DataType::Float32, false)));
        let schema = Arc::new(Schema::new(fields));
        let mut cols: Vec<ArrayRef> = vec![
            Arc::new(UInt32Array::from_iter_values(rows.iter().map(|r| r.cid))),
            Arc::new(StringArray::from_iter_values(rows.iter().map(|r| {
                if r.is_decoy {
                    "decoy"
                } else {
                    "target"
                }
            }))),
            Arc::new(UInt32Array::from_iter_values(rows.iter().map(|r| r.base))),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| format!("PEPTIDEK{}", r.cid)),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter().map(|r| format!("sp|P{:04}|_YEAST", r.cid)),
            )),
            Arc::new(Float64Array::from_iter_values(rows.iter().map(|_| 2.0))),
            Arc::new(Float64Array::from_iter_values(
                rows.iter().map(|r| r.prelim),
            )),
            Arc::new(Float64Array::from_iter_values(rows.iter().map(|r| r.mz))),
            Arc::new(Float64Array::from_iter_values(rows.iter().map(|r| r.rt))),
            Arc::new(Float64Array::from_iter_values(
                rows.iter().map(|r| r.rt - 1.0),
            )),
            Arc::new(Float64Array::from_iter_values(
                rows.iter().map(|r| r.rt + 1.0),
            )),
            Arc::new(Int32Array::from_iter_values(
                rows.iter().map(|r| r.peak_rank),
            )),
            Arc::new(Float32Array::from_iter_values(rows.iter().map(|r| r.fa))),
            Arc::new(Float64Array::from_iter_values(rows.iter().map(|r| r.fb))),
        ];
        for h in 0..helpers.len() as u32 {
            cols.push(Arc::new(Float32Array::from_iter_values(rows.iter().map(
                |r| ((r.cid * (7 + h)) % 23) as f32 * 0.04 + r.peak_rank as f32 * 0.01,
            ))));
        }
        let mut bw =
            mumdia_io::table::BatchWriter::with_row_group_rows(path, schema.clone(), 64).unwrap();
        bw.write(&RecordBatch::try_new(schema, cols).unwrap())
            .unwrap();
        bw.close().unwrap();
        std::fs::write(
            format!("{path}.schema.json"),
            r#"{"feature_columns":["feat_a","feat_b","frag_cosine","frag_corr","log_apex_intensity","rt_error_signed","rt_error_abs","im_error_abs"],"schema_id":"t3d3-test"}"#,
        )
        .unwrap();
    };

    // 3 overlapping bands over cids 0..720 with duplicate peak ranks and score ties/wins.
    // Overlap 0<->1: 240..280 (even wins band 0, odd wins band 1; 240 ties -> band 0).
    // Overlap 1<->2: 480..520 (even wins band 2, odd wins band 1; 480 ties -> band 1).
    let mut b0 = Vec::new();
    for c in 0u32..280 {
        let sc = if c == 240 {
            5.0
        } else if (240..280).contains(&c) {
            if c % 2 == 0 {
                9.0
            } else {
                2.0
            }
        } else {
            4.0 + (c % 7) as f64 * 0.1
        };
        b0.push(mk_row(c, sc, 0, 0.0));
        if c % 40 == 0 {
            b0.push(mk_row(c, sc - 0.5, 1, 0.0));
        }
    }
    let mut b1 = Vec::new();
    for c in 240u32..520 {
        let sc = if c == 240 || c == 480 {
            5.0
        } else if (240..280).contains(&c) || (480..520).contains(&c) {
            if c % 2 == 0 {
                2.0
            } else {
                9.0
            }
        } else {
            4.0 + (c % 7) as f64 * 0.1
        };
        b1.push(mk_row(c, sc, 0, 0.01));
        if c % 40 == 0 {
            b1.push(mk_row(c, sc - 0.5, 1, 0.01));
        }
    }
    let mut b2 = Vec::new();
    for c in 480u32..720 {
        let sc = if c == 480 {
            5.0
        } else if (480..520).contains(&c) {
            if c % 2 == 0 {
                9.0
            } else {
                2.0
            }
        } else {
            4.0 + (c % 7) as f64 * 0.1
        };
        b2.push(mk_row(c, sc, 0, 0.02));
    }
    let d0: Vec<u32> = (240u32..280).filter(|&c| c != 240 && c % 2 == 1).collect();
    let mut d1: Vec<u32> = (240u32..280).filter(|&c| c == 240 || c % 2 == 0).collect();
    d1.extend((480u32..520).filter(|&c| c != 480 && c % 2 == 0));
    let d2: Vec<u32> = (480u32..520).filter(|&c| c == 480 || c % 2 == 1).collect();
    let drops = vec![d0, d1, d2];

    let mut pooled = Vec::new();
    for (rows, drop_ids) in [(&b0, &drops[0]), (&b1, &drops[1]), (&b2, &drops[2])] {
        for r in rows {
            if drop_ids.binary_search(&r.cid).is_err() {
                pooled.push(r.clone());
            }
        }
    }

    let p0 = scratch("lpl27_b0.parquet");
    let p1 = scratch("lpl27_b1.parquet");
    let p2 = scratch("lpl27_b2.parquet");
    let pp = scratch("lpl27_pooled.parquet");
    write_rows(&p0, &b0);
    write_rows(&p1, &b1);
    write_rows(&p2, &b2);
    write_rows(&pp, &pooled);

    let bands = vec![p0.clone(), p1.clone(), p2.clone()];
    let sources = [0u32, 0, 0];
    let out_pool = scratch("lpl27_out_pool.parquet");
    let out_stream = scratch("lpl27_out_stream.parquet");
    let out_empty = scratch("lpl27_out_empty.parquet");
    let work = scratch("lpl27_work");

    for prefilter in [0.0, 0.35] {
        let cfg = RescoreConfig {
            classifier: RescorerKind::NativeTda,
            folds: 3,
            min_train_decoys: 10,
            prefilter_min_psms: 100,
            prefilter_keep_decoys: prefilter,
            prefilter_features: Some(vec!["feat_a".to_string(), "feat_b".to_string()]),
            ..Default::default()
        };
        let wp = run_hashed(RescoreParams {
            competed: std::slice::from_ref(&pp),
            sources: None,
            out: &out_pool,
            work_dir: &work,
            script_dir: "scripts",
            cfg: &cfg,
            config_hash: "test",
            shadow: None,
        })
        .unwrap();
        let ws = run_hashed_with_drops(
            RescoreParams {
                competed: &bands,
                sources: Some(&sources),
                out: &out_stream,
                work_dir: &work,
                script_dir: "scripts",
                cfg: &cfg,
                config_hash: "test",
                shadow: None,
            },
            Some(&drops),
        )
        .unwrap();
        let empty_drops = vec![Vec::new()];
        let we = run_hashed_with_drops(
            RescoreParams {
                competed: std::slice::from_ref(&pp),
                sources: None,
                out: &out_empty,
                work_dir: &work,
                script_dir: "scripts",
                cfg: &cfg,
                config_hash: "test",
                shadow: None,
            },
            Some(&empty_drops),
        )
        .unwrap();
        assert_eq!(ws.rows, wp.rows, "prefilter={prefilter}");
        assert_eq!(we.rows, wp.rows, "prefilter={prefilter}");
        assert_eq!(
            std::fs::read(&out_stream).unwrap(),
            std::fs::read(&out_pool).unwrap(),
            "prefilter={prefilter}: streamed drops must be byte-identical to pooled"
        );
        assert_eq!(
            std::fs::read(&out_empty).unwrap(),
            std::fs::read(&out_pool).unwrap(),
            "prefilter={prefilter}: all-empty drops must be byte-identical to None"
        );
        let rep_s: serde_json::Value =
            mumdia_io::json::read_json(&format!("{out_stream}.report.json")).unwrap();
        let rep_p: serde_json::Value =
            mumdia_io::json::read_json(&format!("{out_pool}.report.json")).unwrap();
        assert!(
            rep_s["params"]["competed_dropped_candidates"]
                .as_u64()
                .unwrap()
                > 0
        );
        assert!(rep_p["params"].get("competed_dropped_candidates").is_none());
    }

    for f in [&p0, &p1, &p2, &pp, &out_pool, &out_stream, &out_empty] {
        let _ = std::fs::remove_file(f);
        let _ = std::fs::remove_file(format!("{f}.schema.json"));
        let _ = std::fs::remove_file(format!("{f}.report.json"));
    }
}
