use super::*;
use mumdia_io::table::{write_table, Col, TableWriter};

/// The label and candidate_id passes read in 65,536-row batches, and their row
/// accounting across a batch boundary -- the absolute row in an error, and the
/// `ncand` cap on the last batch -- is the only genuinely new logic in them. Nothing
/// covered it: every other fixture in this file is six rows.
#[test]
fn labels_and_ids_are_read_across_a_batch_boundary() {
    let dir = std::env::temp_dir().join(format!("mumdia_idx_batch_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let n = PREC_BATCH_ROWS + 5;
    let path = |t: &str| dir.join(t).to_str().unwrap().to_string();

    let good = path("good.parquet");
    write_table(
        &good,
        vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::Str(
                "label".into(),
                (0..n)
                    .map(|i| if i % 2 == 0 { "target" } else { "decoy" }.to_string())
                    .collect(),
            ),
        ],
    )
    .unwrap();
    let t = TableFile::open(&good).unwrap();
    let decoy = read_is_decoy(&t, &good).unwrap();
    assert_eq!(decoy.len(), n, "one value per row across both batches");
    assert!(!decoy[0] && decoy[1]);
    // The rows either side of the boundary, and the last row of the short batch.
    assert_eq!(decoy[PREC_BATCH_ROWS - 1], (PREC_BATCH_ROWS - 1) % 2 == 1);
    assert_eq!(decoy[PREC_BATCH_ROWS], PREC_BATCH_ROWS % 2 == 1);
    assert_eq!(decoy[n - 1], (n - 1) % 2 == 1);
    check_candidate_ids(&t, &good, 0, n).unwrap();
    // A band: the ids start at an offset and only `ncand` of them are checked.
    check_candidate_ids(&t, &good, 0, PREC_BATCH_ROWS).unwrap();

    // A wrong id in the SECOND batch must be named by its absolute row.
    let bad = path("bad_id.parquet");
    let mut ids: Vec<u32> = (0..n as u32).collect();
    ids[PREC_BATCH_ROWS + 2] = 7;
    write_table(
        &bad,
        vec![
            Col::U32("candidate_id".into(), ids),
            Col::Str("label".into(), vec!["target".to_string(); n]),
        ],
    )
    .unwrap();
    let t = TableFile::open(&bad).unwrap();
    let err = check_candidate_ids(&t, &bad, 0, n).unwrap_err().to_string();
    assert!(
        err.contains(&format!("row {}", PREC_BATCH_ROWS + 2)) && err.contains("candidate_id 7"),
        "{err}"
    );

    // A NULL label in the second batch, likewise.
    let nulls = path("null_label.parquet");
    let mut labels: Vec<Option<String>> = vec![Some("target".to_string()); n];
    labels[PREC_BATCH_ROWS + 1] = None;
    write_table(
        &nulls,
        vec![
            Col::U32("candidate_id".into(), (0..n as u32).collect()),
            Col::OptStr("label".into(), labels),
        ],
    )
    .unwrap();
    let t = TableFile::open(&nulls).unwrap();
    // The row is in the error's source and the path in its context, so the whole
    // chain has to be formatted (`{:#}`), as mumdia-io's own test of this does.
    let err = format!("{:#}", read_is_decoy(&t, &nulls).unwrap_err());
    assert!(
        err.contains(&(PREC_BATCH_ROWS + 1).to_string()),
        "the null must be named by its absolute row: {err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Six candidates at m/z 400, 450, 500, 520, 600, 650 with two fragments each, written
/// in row groups of two rows so a range crosses row-group boundaries on both tables.
/// `frag_order` is the candidate order of the fragment table: `[0, 1, 2, 3, 4, 5]` is
/// sorted by candidate_id (the writers' contract); anything else exercises the scan
/// fallback of a range load.
fn build_six_lib(dir: &std::path::Path, tag: &str, frag_order: &[usize]) -> (String, String) {
    let p = dir
        .join(format!("prec_{tag}.parquet"))
        .to_str()
        .unwrap()
        .to_string();
    let f = dir
        .join(format!("frag_{tag}.parquet"))
        .to_str()
        .unwrap()
        .to_string();
    let mz = [400.0, 450.0, 500.0, 520.0, 600.0, 650.0];
    let mut w = TableWriter::new(&p).with_row_group_rows(2);
    w.write_cols(vec![
        Col::U32("candidate_id".into(), (0..6).collect()),
        Col::U32("peptidoform_id".into(), (10..16).collect()),
        Col::U32("base_peptide_id".into(), (20..26).collect()),
        Col::Str(
            "peptidoform".into(),
            (0..6).map(|i| format!("PEPTIDE{i}K")).collect(),
        ),
        Col::I32("charge".into(), vec![2; 6]),
        Col::F64("precursor_mz".into(), mz.to_vec()),
        Col::F32(
            "predicted_irt".into(),
            (0..6).map(|i| i as f32 * 10.0).collect(),
        ),
        Col::Str(
            "label".into(),
            (0..6)
                .map(|i| if i % 2 == 0 { "target" } else { "decoy" }.to_string())
                .collect(),
        ),
        Col::Str("protein".into(), (0..6).map(|i| format!("P{i}")).collect()),
    ])
    .unwrap();
    w.close().unwrap();
    let mut cid = Vec::new();
    let mut fmz = Vec::new();
    let mut fint = Vec::new();
    let mut name = Vec::new();
    for &c in frag_order {
        for (k, off) in [100.0, 200.0].iter().enumerate() {
            cid.push(c as u32);
            fmz.push(off + 10.0 * c as f64);
            fint.push(1.0 - 0.1 * k as f32);
            name.push(if k == 0 {
                "b2".to_string()
            } else {
                "y3".to_string()
            });
        }
    }
    let mut w = TableWriter::new(&f).with_row_group_rows(2);
    w.write_cols(vec![
        Col::U32("candidate_id".into(), cid),
        Col::F64("mz".into(), fmz),
        Col::F32("predicted_intensity".into(), fint),
        Col::Str("name".into(), name),
    ])
    .unwrap();
    w.close().unwrap();
    (p, f)
}

/// The precursors with `precursor_mz` in `[lo, hi]` and their fragments, loaded as a
/// row span the way an m/z band of a grouped run is ([`Library::precursor_row_span`]).
fn load_range(p: &str, f: &str, lo: f64, hi: f64) -> Result<Library> {
    let span = Library::precursor_row_span(p, lo, hi)?;
    Library::load_for_stage(p, f, None, Some(span), 8, false)
}

fn name_ids(ids: &NameIds, r: std::ops::Range<usize>) -> Vec<u16> {
    let mut out = Vec::new();
    ids.slice(r).map_into(&mut out, |id| id);
    out
}

fn frag_slice(lib: &Library, c: usize) -> (Vec<f32>, Vec<f32>, Vec<String>) {
    let r = lib.frag_range(c as u32);
    (
        lib.frag_mz[r.clone()].to_vec(),
        lib.frag_int[r.clone()].to_vec(),
        name_ids(&lib.frag_name_id, r)
            .iter()
            .map(|&id| lib.frag_name_dict[id as usize].clone())
            .collect(),
    )
}

#[test]
fn range_load_is_the_slice_of_the_full_load() {
    let dir = std::env::temp_dir().join(format!("mumdia_index_range_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (p, f) = build_six_lib(&dir, "sorted", &[0, 1, 2, 3, 4, 5]);
    let full = Library::load_for_stage(&p, &f, None, None, 8, false).unwrap();
    assert_eq!(full.global_offset, 0);
    // [440, 530] covers 450, 500, 520: file rows 1..4, crossing two row groups.
    let part = load_range(&p, &f, 440.0, 530.0).unwrap();
    assert_eq!(part.n_candidates(), 3);
    assert_eq!(part.global_offset, 1);
    for c in 0..3 {
        let (a, b) = (part.cand(c as u32), full.cand(c as u32 + 1));
        assert_eq!(a.peptidoform, b.peptidoform);
        assert_eq!(a.base_peptide_id, b.base_peptide_id);
        assert_eq!(a.precursor_mz, b.precursor_mz);
        assert_eq!(a.is_decoy, b.is_decoy);
        assert_eq!(frag_slice(&part, c), frag_slice(&full, c + 1));
    }
    assert_eq!(part.frag_mz.len(), 6);
    assert_eq!(part.candidate_range(499.0, 501.0), (1, 2));
    // The two halves of the library cover it exactly once.
    let lo = load_range(&p, &f, 0.0, 470.0).unwrap();
    let hi = load_range(&p, &f, 470.0, 1000.0).unwrap();
    assert_eq!((lo.n_candidates(), lo.global_offset), (2, 0));
    assert_eq!((hi.n_candidates(), hi.global_offset), (4, 2));
    assert!(load_range(&p, &f, 700.0, 800.0).is_err());
}

#[test]
fn band_slice_file_loads_with_the_fragment_offset_and_matches_the_range_load() {
    let dir = std::env::temp_dir().join(format!("mumdia_index_band_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (p, f) = build_six_lib(&dir, "band", &[0, 1, 2, 3, 4, 5]);
    let full = Library::load_for_stage(&p, &f, None, None, 8, false).unwrap();
    // The band of rows 1..4 written as its own table, ids 0..3.
    let band = dir.join("band_prec.parquet").to_str().unwrap().to_string();
    let n = crate::groups::write_band_slice(&p, 1, 3, &band).unwrap();
    assert_eq!(n, 3);
    let ids = mumdia_io::table::TableFile::open(&band)
        .unwrap()
        .u32("candidate_id")
        .unwrap();
    assert_eq!(ids, vec![0, 1, 2]);
    let lib = Library::load_for_stage(&band, &f, Some(1), None, 8, false).unwrap();
    assert_eq!(lib.n_candidates(), 3);
    assert_eq!(lib.global_offset, 1);
    for c in 0..3 {
        assert_eq!(lib.peptidoform(c as u32), full.peptidoform(c as u32 + 1));
        assert_eq!(frag_slice(&lib, c), frag_slice(&full, c + 1));
    }
    // Same content as loading the band by m/z from the whole file.
    let by_mz = load_range(&p, &f, 440.0, 530.0).unwrap();
    for c in 0..3 {
        assert_eq!(frag_slice(&lib, c), frag_slice(&by_mz, c));
        assert_eq!(lib.prec_mz[c], by_mz.prec_mz[c]);
    }
    // And as loading the same rows by span, with no band file at all: what a grouped
    // run does wherever nothing rewrites the band's precursor table.
    let by_span = Library::load_for_stage(&p, &f, None, Some((1, 3)), 8, false).unwrap();
    assert_eq!(by_span.global_offset, lib.global_offset);
    assert_eq!(by_span.n_candidates(), lib.n_candidates());
    assert_eq!(by_span.frag_mz, lib.frag_mz);
    assert_eq!(by_span.frag_int, lib.frag_int);
    assert_eq!(by_span.frag_name_id, lib.frag_name_id);
    assert_eq!(by_span.frag_name_dict, lib.frag_name_dict);
    assert_eq!(by_span.prec_mz, lib.prec_mz);
    assert_eq!(by_span.frag_offsets, lib.frag_offsets);
    for c in 0..3u32 {
        let (a, b) = (by_span.cand(c), lib.cand(c));
        assert_eq!((a.base_peptide_id, a.charge), (b.base_peptide_id, b.charge));
        assert_eq!(by_span.frag_range(c), lib.frag_range(c));
        assert_eq!((a.peptidoform, a.protein), (b.peptidoform, b.protein));
        assert_eq!(
            (
                a.precursor_mz.to_bits(),
                a.predicted_irt.to_bits(),
                a.is_decoy
            ),
            (
                b.precursor_mz.to_bits(),
                b.predicted_irt.to_bits(),
                b.is_decoy
            )
        );
    }
    // The seed's payload-free load of the same span is the same library without the
    // fragment payload.
    let mz_only = Library::load_mz_only_for_stage(&p, &f, None, Some((1, 3))).unwrap();
    assert!(mz_only.fragment_payload_released());
    assert_eq!(mz_only.global_offset, lib.global_offset);
    assert_eq!(mz_only.frag_mz, lib.frag_mz);
    assert_eq!(mz_only.frag_offsets, lib.frag_offsets);
    assert_eq!(mz_only.prec_mz, lib.prec_mz);
    assert!(Library::load_mz_only_for_stage(&p, &f, Some(2), Some((1, 3))).is_err());
    // A span with its own first row as the fragment offset is the same request; any
    // other offset is refused.
    assert!(Library::load_for_stage(&p, &f, Some(1), Some((1, 3)), 8, false).is_ok());
    assert!(Library::load_for_stage(&p, &f, Some(2), Some((1, 3)), 8, false).is_err());
    assert!(Library::load_for_stage(&p, &f, None, Some((1, 0)), 8, false).is_err());
}

/// The FIRST band starts at library row 0, and it is still a band: the shared fragment
/// table holds every other candidate's rows, which the load must skip. Inferring
/// "this is a band" from a non-zero offset made this case read the whole table and fail
/// on the first foreign id, which is what every group-0 of a real run hit.
#[test]
fn the_band_at_library_row_zero_is_still_a_band() {
    let dir = std::env::temp_dir().join(format!("mumdia_index_band0_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (p, f) = build_six_lib(&dir, "band0", &[0, 1, 2, 3, 4, 5]);
    let full = Library::load_for_stage(&p, &f, None, None, 8, false).unwrap();
    let band = dir.join("band0_prec.parquet").to_str().unwrap().to_string();
    assert_eq!(crate::groups::write_band_slice(&p, 0, 2, &band).unwrap(), 2);
    let lib = Library::load_for_stage(&band, &f, Some(0), None, 8, false).unwrap();
    assert_eq!(lib.n_candidates(), 2);
    assert_eq!(lib.global_offset, 0);
    for c in 0..2 {
        assert_eq!(lib.peptidoform(c as u32), full.peptidoform(c as u32));
        assert_eq!(frag_slice(&lib, c), frag_slice(&full, c));
    }
}

/// Write a fragment table whose `name` column is encoded as the caller asks: parquet's
/// dictionary encoding (the writers' default), plain (dictionary off), or a dictionary
/// that overflows its page-size limit and falls back to plain part way through the
/// column chunk. The reader must produce the same library from all three.
fn write_named_fragments(
    path: &str,
    cid: &[u32],
    names: &[&str],
    encoding: &str,
    row_group_rows: usize,
) {
    use arrow::array::{Float32Array, Float64Array, StringArray, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::WriterProperties;
    let n = cid.len();
    let schema = std::sync::Arc::new(Schema::new(vec![
        Field::new("candidate_id", DataType::UInt32, false),
        Field::new("mz", DataType::Float64, false),
        Field::new("predicted_intensity", DataType::Float32, false),
        Field::new("name", DataType::Utf8, false),
    ]));
    let batch = arrow::record_batch::RecordBatch::try_new(
        schema.clone(),
        vec![
            std::sync::Arc::new(UInt32Array::from(cid.to_vec())),
            std::sync::Arc::new(Float64Array::from(
                (0..n).map(|i| 150.0 + i as f64).collect::<Vec<_>>(),
            )),
            std::sync::Arc::new(Float32Array::from(
                (0..n).map(|i| 1.0 / (1 + i) as f32).collect::<Vec<_>>(),
            )),
            std::sync::Arc::new(StringArray::from(names.to_vec())),
        ],
    )
    .unwrap();
    let mut props = WriterProperties::builder().set_max_row_group_row_count(Some(row_group_rows));
    props = match encoding {
        "dictionary" => props,
        "plain" => props.set_dictionary_enabled(false),
        // A 16-byte dictionary page limit overflows after a handful of distinct names,
        // so the chunk switches to plain pages part way through.
        "fallback" => props
            .set_dictionary_page_size_limit(16)
            .set_data_page_row_count_limit(2)
            .set_write_batch_size(2),
        other => panic!("unknown encoding {other}"),
    };
    let file = std::fs::File::create(path).unwrap();
    let mut w = ArrowWriter::try_new(file, schema, Some(props.build())).unwrap();
    w.write(&batch).unwrap();
    let meta = w.close().unwrap();
    // The fixture must be what it says: otherwise the three arms test one encoding.
    use parquet::basic::Encoding;
    let enc_of = |rg: usize| {
        let col = meta.row_group(rg).column(3);
        (
            col.dictionary_page_offset().is_some(),
            col.encodings().any(|e| e == Encoding::PLAIN),
        )
    };
    let (has_dict, has_plain) = enc_of(0);
    match encoding {
        "dictionary" => assert!(has_dict, "dictionary fixture has no dictionary page"),
        "plain" => assert!(!has_dict, "plain fixture has a dictionary page"),
        _ => {
            let any_fallback = (0..meta.num_row_groups()).any(|r| {
                let (d, pl) = enc_of(r);
                d && pl
            });
            assert!(
                any_fallback || (has_dict && has_plain),
                "fallback fixture never fell back to plain pages"
            );
        }
    }
}

/// The fragment names are interned per dictionary key now rather than per row, and the
/// dictionary must be exactly what the per-row map built: ids in FIRST-APPEARANCE order
/// over the rows the load keeps, never over the rows a partial load skips. The
/// reference below is that per-row map, run over the table.
#[test]
fn fragment_names_are_interned_in_first_appearance_order_over_in_range_rows() {
    let dir = unique_dir("name_intern");
    std::fs::create_dir_all(&dir).unwrap();
    let (p, _) = build_six_lib(&dir, "names", &[0, 1, 2, 3, 4, 5]);
    // Three fragments per candidate, sorted by candidate. Candidates 0, 4 and 5 carry
    // names nobody in the band 1..=3 uses, and the band's own first appearances are in
    // an order unlike the full table's.
    let cid: Vec<u32> = (0..6u32).flat_map(|c| [c, c, c]).collect();
    let names: Vec<&str> = vec![
        "a0", "b2", "y1", // 0
        "y7", "b2", "y7", // 1
        "b3", "y1", "y7", // 2
        "y9^2", "b3", "b2", // 3
        "zz4", "a0", "y1", // 4
        "zz5", "zz5", "y9^2", // 5
    ];
    let reference = |lo: u32, hi: u32| -> (Vec<String>, NameIds) {
        let mut dict: Vec<String> = Vec::new();
        let mut map: std::collections::HashMap<&str, u16> = Default::default();
        let mut ids = Vec::new();
        for (c, n) in cid.iter().zip(&names) {
            if *c < lo || *c >= hi {
                continue;
            }
            let id = *map.entry(n).or_insert_with(|| {
                dict.push(n.to_string());
                (dict.len() - 1) as u16
            });
            ids.push(id);
        }
        (dict, ids.into())
    };
    // (full dictionary, full ids, range dictionary, range ids) of the first arm.
    type NameArrays = (Vec<String>, NameIds, Vec<String>, NameIds);
    let mut seen: Option<NameArrays> = None;
    for enc in ["dictionary", "plain", "fallback"] {
        for rg in [2usize, 1024] {
            let f = dir
                .join(format!("frag_{enc}_{rg}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            write_named_fragments(&f, &cid, &names, enc, rg);
            let full = Library::load_for_stage(&p, &f, None, None, 8, false).unwrap();
            let (dict, ids) = reference(0, 6);
            assert_eq!(
                full.frag_name_dict, dict,
                "{enc}/{rg}: full-load dictionary"
            );
            assert_eq!(full.frag_name_id, ids, "{enc}/{rg}: full-load ids");
            // [440, 530] is candidates 1..=3.
            let part = load_range(&p, &f, 440.0, 530.0).unwrap();
            let (pdict, pids) = reference(1, 4);
            assert_eq!(part.frag_name_dict, pdict, "{enc}/{rg}: range dictionary");
            assert_eq!(part.frag_name_id, pids, "{enc}/{rg}: range ids");
            assert!(
                !part
                    .frag_name_dict
                    .iter()
                    .any(|n| n.starts_with("zz") || n == "a0"),
                "a skipped row's name reached the band's dictionary"
            );
            let got = (
                full.frag_name_dict.clone(),
                full.frag_name_id.clone(),
                part.frag_name_dict.clone(),
                part.frag_name_id.clone(),
            );
            match &seen {
                None => seen = Some(got),
                Some(s) => assert_eq!(s, &got, "{enc}/{rg} differs from the first encoding"),
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// The ids are one byte each up to 256 names and two beyond, and either way they are the
/// per-row first-appearance ids: through the merge of parts that are each small enough for a
/// byte (`spread`) or not (`cycled`), through the scatter that overwrites those parts' ids on
/// an unsorted table, on a band, at one thread and at several.
#[test]
fn name_ids_widen_past_256_names_on_every_load_path() {
    let dir = unique_dir("name_width");
    std::fs::create_dir_all(&dir).unwrap();
    let (p, _) = build_six_lib(&dir, "width", &[0, 1, 2, 3, 4, 5]);
    // Past FRAG_BATCH_ROWS, so the parts start from the peeked dictionary; and below it.
    for n in [3_000usize, FRAG_BATCH_ROWS + 600] {
        for n_names in [255usize, 256, 257, 700] {
            for (layout, cycled, sorted) in [
                ("cycled", true, true),
                ("spread", false, true),
                ("unsorted", true, false),
            ] {
                let cid: Vec<u32> = (0..n)
                    .map(|i| (i * 6 / n) as u32)
                    .map(|c| if sorted { c } else { 5 - c })
                    .collect();
                let text: Vec<String> = (0..n)
                    .map(|i| format!("n{}", if cycled { i % n_names } else { i * n_names / n }))
                    .collect();
                let names: Vec<&str> = text.iter().map(String::as_str).collect();
                let f = dir
                    .join(format!("{layout}_{n}_{n_names}.parquet"))
                    .to_str()
                    .unwrap()
                    .to_string();
                write_named_fragments(&f, &cid, &names, "dictionary", n / 7);
                let reference = |lo: u32, hi: u32| {
                    let mut dict: Vec<String> = Vec::new();
                    let mut map: std::collections::HashMap<&str, u16> = Default::default();
                    let mut rows: Vec<(u32, u16)> = Vec::new();
                    for (&c, &s) in cid.iter().zip(&names) {
                        if (lo..hi).contains(&c) {
                            let id = *map.entry(s).or_insert_with(|| {
                                dict.push(s.to_string());
                                (dict.len() - 1) as u16
                            });
                            rows.push((c, id));
                        }
                    }
                    rows.sort_by_key(|&(c, _)| c);
                    (dict, rows.into_iter().map(|(_, id)| id).collect::<Vec<_>>())
                };
                for threads in [1usize, 6] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    let what = format!("{layout} n={n} names={n_names} threads={threads}");
                    let (full, band) = pool.install(|| {
                        (
                            Library::load_for_stage(&p, &f, None, None, 8, false).unwrap(),
                            load_range(&p, &f, 440.0, 530.0).unwrap(),
                        )
                    });
                    for (lib, (dict, ids)) in [(&full, reference(0, 6)), (&band, reference(1, 4))] {
                        assert_eq!(lib.frag_name_dict, dict, "{what}: dictionary");
                        assert_eq!(name_ids(&lib.frag_name_id, 0..ids.len()), ids, "{what}");
                        let width = if dict.len() <= 256 { 1 } else { 2 };
                        assert_eq!(lib.frag_name_id.bytes(), width * ids.len(), "{what}");
                    }
                }
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn range_load_of_an_unsorted_fragment_table_scans_and_still_matches() {
    let dir = std::env::temp_dir().join(format!("mumdia_index_unsorted_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (p, f) = build_six_lib(&dir, "shuffled", &[3, 0, 5, 1, 4, 2]);
    let full = Library::load_for_stage(&p, &f, None, None, 8, false).unwrap();
    let part = load_range(&p, &f, 440.0, 530.0).unwrap();
    assert_eq!(part.n_candidates(), 3);
    for c in 0..3 {
        assert_eq!(frag_slice(&part, c), frag_slice(&full, c + 1));
    }
}

fn build_tiny_lib(dir: &std::path::Path) -> (String, String) {
    let p = dir.join("prec.parquet").to_str().unwrap().to_string();
    let f = dir.join("frag.parquet").to_str().unwrap().to_string();
    // two candidates, sorted by precursor m/z
    write_table(
        &p,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1]),
            Col::U32("peptidoform_id".into(), vec![0, 1]),
            Col::U32("base_peptide_id".into(), vec![0, 1]),
            Col::Str(
                "peptidoform".into(),
                vec!["PEPTIDEK".into(), "SAMPLER".into()],
            ),
            Col::I32("charge".into(), vec![2, 2]),
            Col::F64("precursor_mz".into(), vec![400.0, 500.0]),
            Col::F32("predicted_irt".into(), vec![10.0, 20.0]),
            Col::Str("label".into(), vec!["target".into(), "decoy".into()]),
            Col::Str("protein".into(), vec!["P1".into(), "P2".into()]),
            Col::I32("n_fragments".into(), vec![2, 2]),
        ],
    )
    .unwrap();
    write_table(
        &f,
        vec![
            Col::U32("candidate_id".into(), vec![0, 0, 1, 1]),
            Col::F64("mz".into(), vec![200.1, 300.2, 250.5, 350.6]),
            Col::F32("predicted_intensity".into(), vec![1.0, 0.8, 0.9, 0.7]),
            Col::Str(
                "name".into(),
                vec!["b2".into(), "y3".into(), "b2".into(), "y3".into()],
            ),
            Col::Str(
                "ion_type".into(),
                vec!["b".into(), "y".into(), "b".into(), "y".into()],
            ),
            Col::I32("ordinal".into(), vec![2, 3, 2, 3]),
            Col::I32("frag_charge".into(), vec![1, 1, 1, 1]),
        ],
    )
    .unwrap();
    (p, f)
}

#[test]
fn page_search_finds_only_in_window_and_tol() {
    // Unique per process: a fixed name races when two `cargo test` runs share a
    // machine, which is the convention docs/14 states and four other test modules
    // already follow.
    let dir = std::env::temp_dir().join(format!("mumdia_index_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (p, f) = build_tiny_lib(&dir);
    let lib = Library::load_for_stage(&p, &f, None, None, 8, true).unwrap();
    assert_eq!(lib.n_candidates(), 2);

    // window covering only candidate 0 (precursor 400)
    let (lo, hi) = lib.candidate_range(399.0, 401.0);
    assert_eq!((lo, hi), (0, 1));

    // probe fragment 200.1 within 20 ppm -> should hit candidate 0 only.
    let mut hits = Vec::new();
    lib.page_search(200.1, 20.0, lo, hi, |cid, mz, _| hits.push((cid, mz)));
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0, 0);

    // fragment of candidate 1 (250.5) must NOT be found in candidate 0's window
    let mut hits2 = Vec::new();
    lib.page_search(250.5, 20.0, lo, hi, |cid, _, _| hits2.push(cid));
    assert!(hits2.is_empty());

    // in candidate 1's window it is found
    let (lo1, hi1) = lib.candidate_range(499.0, 501.0);
    let mut hits3 = Vec::new();
    lib.page_search(250.5, 20.0, lo1, hi1, |cid, _, _| hits3.push(cid));
    assert_eq!(hits3, vec![1]);
}

/// The bucketed build sorts every posting by m/z and cuts the result into
/// `bucket_size` chunks, so a run of equal m/z (a shared ion such as y1) can cross
/// bucket edges. A probe whose f32 lower bound equals that m/z must read the whole run,
/// not only the postings from the last bucket whose minimum is at or below the bound.
#[test]
fn page_search_reads_a_run_of_equal_mz_across_bucket_edges() {
    let dir = unique_dir("page_search_runs");
    // One fragment per candidate. In buckets of two, the first library sorts to
    // [100, 147 | 147, 160 | 200, 210] (the run crosses one edge), the second to
    // [100, 147 | 147, 147 | 147, 160] (the run spans three buckets).
    for (tag, mz) in [
        ("edge", [100.0, 147.0, 147.0, 160.0, 200.0, 210.0]),
        ("span", [100.0, 147.0, 147.0, 147.0, 147.0, 160.0]),
    ] {
        let sub = dir.join(tag);
        std::fs::create_dir_all(&sub).unwrap();
        let p = sub.join("prec.parquet").to_str().unwrap().to_string();
        let f = sub.join("frag.parquet").to_str().unwrap().to_string();
        let n = mz.len();
        let ids: Vec<u32> = (0..n as u32).collect();
        write_table(
            &p,
            vec![
                Col::U32("candidate_id".into(), ids.clone()),
                Col::U32("peptidoform_id".into(), ids.clone()),
                Col::U32("base_peptide_id".into(), ids.clone()),
                Col::Str(
                    "peptidoform".into(),
                    (0..n).map(|i| format!("PEPTIDE{i}K")).collect(),
                ),
                Col::I32("charge".into(), vec![2; n]),
                Col::F64(
                    "precursor_mz".into(),
                    (0..n).map(|i| 400.0 + i as f64).collect(),
                ),
                Col::F32("predicted_irt".into(), vec![10.0; n]),
                Col::Str(
                    "label".into(),
                    (0..n)
                        .map(|i| {
                            if i.is_multiple_of(2) {
                                "target"
                            } else {
                                "decoy"
                            }
                            .to_string()
                        })
                        .collect(),
                ),
                Col::Str("protein".into(), (0..n).map(|i| format!("P{i}")).collect()),
            ],
        )
        .unwrap();
        write_table(
            &f,
            vec![
                Col::U32("candidate_id".into(), ids),
                Col::F64("mz".into(), mz.to_vec()),
                Col::F32("predicted_intensity".into(), vec![1.0; n]),
                Col::Str("name".into(), vec!["y1".to_string(); n]),
            ],
        )
        .unwrap();
        let lib = Library::load_for_stage(&p, &f, None, None, 2, true).unwrap();
        // At zero tolerance the probe's lower bound is the run's m/z itself.
        let mut hits = Vec::new();
        lib.page_search(147.0, 0.0, 0, n as u32, |cid, _, _| hits.push(cid));
        hits.sort_unstable();
        let want: Vec<u32> = (0..n as u32).filter(|&c| mz[c as usize] == 147.0).collect();
        assert_eq!(hits, want, "{tag}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Write a library whose numeric columns can be poisoned, into a caller-unique
/// directory. Mirrors `build_tiny_lib` but parameterised on the two values whose
/// non-finite forms the loader must reject.
fn build_lib_values(dir: &std::path::Path, pmz: Vec<f64>, frag_mz: Vec<f64>) -> (String, String) {
    std::fs::create_dir_all(dir).unwrap();
    let p = dir.join("prec.parquet").to_str().unwrap().to_string();
    let f = dir.join("frag.parquet").to_str().unwrap().to_string();
    write_table(
        &p,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1]),
            Col::U32("peptidoform_id".into(), vec![0, 1]),
            Col::U32("base_peptide_id".into(), vec![0, 1]),
            Col::Str(
                "peptidoform".into(),
                vec!["PEPTIDEK".into(), "SAMPLER".into()],
            ),
            Col::I32("charge".into(), vec![2, 2]),
            Col::F64("precursor_mz".into(), pmz),
            Col::F32("predicted_irt".into(), vec![10.0, 20.0]),
            Col::Str("label".into(), vec!["target".into(), "decoy".into()]),
            Col::Str("protein".into(), vec!["P1".into(), "P2".into()]),
            Col::I32("n_fragments".into(), vec![1, 1]),
        ],
    )
    .unwrap();
    write_table(
        &f,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1]),
            Col::F64("mz".into(), frag_mz),
            Col::F32("predicted_intensity".into(), vec![1.0, 0.9]),
            Col::Str("name".into(), vec!["b2".into(), "y3".into()]),
            Col::Str("ion_type".into(), vec!["b".into(), "y".into()]),
            Col::I32("ordinal".into(), vec![2, 3]),
            Col::I32("frag_charge".into(), vec![1, 1]),
        ],
    )
    .unwrap();
    (p, f)
}

fn unique_dir(tag: &str) -> std::path::PathBuf {
    // Unique per process so two concurrent `cargo test` runs cannot race, per the
    // convention in docs/14.
    std::env::temp_dir().join(format!("mumdia_index_{tag}_{}", std::process::id()))
}

/// A fragment table for `n_cand` candidates with 0..=6 fragments each, names drawn from
/// a small vocabulary in a scrambled order, written in `row_group_rows`-row groups.
/// `order` is the candidate order of the rows: ascending (the writers' layout),
/// shuffled (an unsorted table), or blocks of ascending ids out of order.
fn write_parts_fragments(path: &str, n_cand: u32, order: &str, row_group_rows: usize) {
    let mut rows: Vec<(u32, f64, f32, String)> = Vec::new();
    let mut state = 0x9e37_79b9_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as u32
    };
    let vocab = ["b2", "y1", "y7", "b3", "y9^2", "b10", "y3", "a2"];
    for c in 0..n_cand {
        for k in 0..(next() % 7) {
            let name = vocab[(next() as usize + c as usize * 3) % vocab.len()];
            rows.push((
                c,
                150.0 + (next() % 180_000) as f64 * 0.01 + k as f64 * 1e-4,
                (next() % 1000) as f32 / 1000.0,
                name.to_string(),
            ));
        }
    }
    match order {
        "ascending" => {}
        "shuffled" => {
            for i in (1..rows.len()).rev() {
                let j = next() as usize % (i + 1);
                rows.swap(i, j);
            }
        }
        "blocks" => {
            // Ascending inside each block of ~50 rows, blocks reversed: every part
            // is ascending on its own, the table is not.
            let blocks: Vec<Vec<_>> = rows.chunks(50).map(|b| b.to_vec()).collect();
            rows = blocks.into_iter().rev().flatten().collect();
        }
        other => panic!("unknown order {other}"),
    }
    let mut w = TableWriter::new(path).with_row_group_rows(row_group_rows);
    w.write_cols(vec![
        Col::U32("candidate_id".into(), rows.iter().map(|r| r.0).collect()),
        Col::F64("mz".into(), rows.iter().map(|r| r.1).collect()),
        Col::F32(
            "predicted_intensity".into(),
            rows.iter().map(|r| r.2).collect(),
        ),
        Col::Str("name".into(), rows.iter().map(|r| r.3.clone()).collect()),
    ])
    .unwrap();
    w.close().unwrap();
}

/// Above 2^32 - 1 fragment rows the offsets are `u64` (`crate::offsets`): forced wide, a
/// whole load and a range load, serial and parted, must place the same fragments at the
/// same offsets as the narrow load.
#[test]
fn a_wide_fragment_load_places_what_a_narrow_one_places() {
    let dir = unique_dir("wide_frag");
    std::fs::create_dir_all(&dir).unwrap();
    let n_cand = 300u32;
    for order in ["ascending", "shuffled"] {
        let f = dir
            .join(format!("frag_{order}.parquet"))
            .to_str()
            .unwrap()
            .to_string();
        write_parts_fragments(&f, n_cand, order, 41);
        for (off, n, partial) in [(0usize, n_cand as usize, false), (50, 120, true)] {
            for parts in [1usize, 4] {
                let narrow = load_fragments(&f, off, n, partial, parts, true).unwrap();
                let wide = crate::offsets::force_wide(|| {
                    load_fragments(&f, off, n, partial, parts, true).unwrap()
                });
                let what = format!("{order} band=({off},{n}) parts={parts}");
                assert!(
                    wide.frag_offsets.is_wide() && !narrow.frag_offsets.is_wide(),
                    "{what}"
                );
                assert!(
                    narrow.frag_offsets.iter().eq(wide.frag_offsets.iter()),
                    "{what}"
                );
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&narrow.frag_mz), bits(&wide.frag_mz), "{what}: mz");
                assert_eq!(bits(&narrow.frag_int), bits(&wide.frag_int), "{what}: int");
                assert_eq!(narrow.frag_name_id, wide.frag_name_id, "{what}: names");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The parallel fragment passes (row-group and page-range parts, atomic counts, the
/// identity placement of an ascending table, per-part name dictionaries merged in part
/// order) must produce the arrays of the serial pass bit for bit, on every layout and
/// every kind of load: whole, a range of the table, and a band against the shared
/// table.
#[test]
fn parallel_fragment_passes_reproduce_the_serial_arrays() {
    let dir = unique_dir("par_frag");
    std::fs::create_dir_all(&dir).unwrap();
    let n_cand = 400u32;
    for order in ["ascending", "shuffled", "blocks"] {
        for rg in [37usize, 1 << 20] {
            let f = dir
                .join(format!("frag_{order}_{rg}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            write_parts_fragments(&f, n_cand, order, rg);
            // (frag_offset, ncand, partial): whole, a middle band, a band at row 0, the
            // tail band.
            for (off, n, partial) in [
                (0usize, n_cand as usize, false),
                (101, 157, true),
                (0, 64, true),
                (300, 100, true),
            ] {
                let serial = load_fragments(&f, off, n, partial, 1, true).unwrap();
                for parts in [2usize, 5, 64] {
                    let par = load_fragments(&f, off, n, partial, parts, true).unwrap();
                    let what = format!("{order} rg={rg} band=({off},{n}) parts={parts}");
                    assert_eq!(par.frag_offsets, serial.frag_offsets, "{what}: offsets");
                    assert_eq!(
                        par.frag_mz.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        serial
                            .frag_mz
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        "{what}: frag_mz"
                    );
                    assert_eq!(
                        par.frag_int.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        serial
                            .frag_int
                            .iter()
                            .map(|v| v.to_bits())
                            .collect::<Vec<_>>(),
                        "{what}: frag_int"
                    );
                    assert_eq!(par.frag_name_id, serial.frag_name_id, "{what}: name ids");
                    assert_eq!(par.frag_name_dict, serial.frag_name_dict, "{what}: dict");
                }
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Two defects of DIFFERENT kinds inside one 65,536-row serial batch, with a part
/// boundary between them: the serial pass sees both in one batch and the parted pass
/// in two parts. Both must refuse the table on the first bad row (row 10), not on the
/// kind of defect a batch happens to check first.
#[test]
fn a_batch_is_refused_on_its_first_bad_row_whatever_the_kind_of_defect() {
    use arrow::array::{Float32Array, Float64Array, StringArray, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    let dir = unique_dir("first_bad_row");
    std::fs::create_dir_all(&dir).unwrap();
    let n = 62_000usize;
    let (early, late) = (10usize, 60_000usize);
    assert!(late < FRAG_BATCH_ROWS, "both defects in one serial batch");
    // 30,000-row groups: the parted pass cuts between the two defects.
    let write = |tag: &str, fault: &str| -> String {
        let f = dir
            .join(format!("{tag}.parquet"))
            .to_str()
            .unwrap()
            .to_string();
        let mut cid: Vec<Option<u32>> = (0..n).map(|i| Some((i / 10) as u32)).collect();
        let mut mz: Vec<Option<f64>> = (0..n).map(|i| Some(200.0 + i as f64 * 1e-3)).collect();
        let mut int: Vec<Option<f32>> = vec![Some(1.0); n];
        let mut name: Vec<Option<&str>> = vec![Some("y1"); n];
        match fault {
            // Pass 1: an out-of-range id early, a NULL id late.
            "oor_then_null_cid" => {
                cid[early] = Some(999_999);
                cid[late] = None;
            }
            // Pass 1, the other way round.
            "null_cid_then_oor" => {
                cid[early] = None;
                cid[late] = Some(999_999);
            }
            // Pass 2: a non-finite intensity early, a NULL m/z late.
            "nan_int_then_null_mz" => {
                int[early] = Some(f32::NAN);
                mz[late] = None;
            }
            // Pass 2: a non-finite m/z early, a NULL name late.
            "inf_mz_then_null_name" => {
                mz[early] = Some(f64::INFINITY);
                name[late] = None;
            }
            // Pass 2: a NULL intensity early, a non-finite m/z late.
            "null_int_then_nan_mz" => {
                int[early] = None;
                mz[late] = Some(f64::NAN);
            }
            other => panic!("unknown fault {other}"),
        }
        let schema = std::sync::Arc::new(Schema::new(vec![
            Field::new("candidate_id", DataType::UInt32, true),
            Field::new("mz", DataType::Float64, true),
            Field::new("predicted_intensity", DataType::Float32, true),
            Field::new("name", DataType::Utf8, true),
        ]));
        let batch = arrow::record_batch::RecordBatch::try_new(
            schema.clone(),
            vec![
                std::sync::Arc::new(UInt32Array::from(cid)),
                std::sync::Arc::new(Float64Array::from(mz)),
                std::sync::Arc::new(Float32Array::from(int)),
                std::sync::Arc::new(StringArray::from(name)),
            ],
        )
        .unwrap();
        let mut w = mumdia_io::table::BatchWriter::with_row_group_rows(&f, schema, 30_000).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();
        f
    };
    let ncand = n / 10;
    for (fault, expect) in [
        (
            "oor_then_null_cid",
            "fragment row 10 references candidate_id 999999",
        ),
        ("null_cid_then_oor", "'candidate_id' has a NULL at row 10"),
        (
            "nan_int_then_null_mz",
            "'predicted_intensity' has a non-finite value",
        ),
        ("inf_mz_then_null_name", "'mz' has a non-finite value"),
        (
            "null_int_then_nan_mz",
            "'predicted_intensity' has a NULL at row 10",
        ),
    ] {
        let f = write(fault, fault);
        for payload in [true, false] {
            let msg = |parts: usize| match load_fragments(&f, 0, ncand, false, parts, payload) {
                Ok(_) => panic!("{fault}: the bad rows must be refused"),
                Err(e) => format!("{e:#}"),
            };
            let serial = msg(1);
            assert!(
                serial.contains(expect),
                "{fault} payload={payload}: the serial pass must name the first bad row, \
                     got {serial}"
            );
            for parts in [2usize, 3] {
                assert_eq!(
                    msg(parts),
                    serial,
                    "{fault} payload={payload} parts={parts}"
                );
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// A broken row in a LATER part must be reported exactly as the serial pass reports
/// it: the first bad row in file order, whichever part finished first.
#[test]
fn a_parallel_load_reports_the_first_bad_row_as_the_serial_load_does() {
    let dir = unique_dir("par_err");
    std::fs::create_dir_all(&dir).unwrap();
    let n = 500usize;
    let mk = |tag: &str, cid: Vec<u32>, mz: Vec<f64>| {
        let f = dir
            .join(format!("{tag}.parquet"))
            .to_str()
            .unwrap()
            .to_string();
        let mut w = TableWriter::new(&f).with_row_group_rows(40);
        w.write_cols(vec![
            Col::U32("candidate_id".into(), cid),
            Col::F64("mz".into(), mz),
            Col::F32("predicted_intensity".into(), vec![1.0; n]),
            Col::Str("name".into(), vec!["y1".to_string(); n]),
        ])
        .unwrap();
        w.close().unwrap();
        f
    };
    let ids: Vec<u32> = (0..n as u32).map(|i| i / 5).collect();
    let mzs: Vec<f64> = (0..n).map(|i| 200.0 + i as f64).collect();
    // Two out-of-range ids, in the fourth and the tenth row group.
    let mut bad_ids = ids.clone();
    bad_ids[150] = 9_999;
    bad_ids[390] = 9_998;
    let f1 = mk("bad_id", bad_ids, mzs.clone());
    // Two non-finite m/z, in the third and the ninth row group.
    let mut bad_mz = mzs.clone();
    bad_mz[90] = f64::INFINITY;
    bad_mz[350] = f64::NAN;
    let f2 = mk("bad_mz", ids.clone(), bad_mz);
    for f in [&f1, &f2] {
        let msg = |parts: usize| match load_fragments(f, 0, 100, false, parts, true) {
            Ok(_) => panic!("{f}: the bad row must be refused"),
            Err(e) => format!("{e:#}"),
        };
        let serial = msg(1);
        for parts in [2, 5, 13] {
            assert_eq!(msg(parts), serial, "{f} with {parts} parts");
        }
    }
    assert!(format!(
        "{:#}",
        load_fragments(&f1, 0, 100, false, 5, true).err().unwrap()
    )
    .contains("fragment row 150 "));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn non_finite_precursor_mz_is_rejected_with_the_row() {
    // A Parquet NULL decodes to NaN. Before the finiteness pass, NaN passed the
    // ascending-m/z check (a bare `<` is false for NaN), and `candidate_range`'s
    // `partition_point` then ran on a slice that was not partitioned by its
    // predicate: with [400, NaN] a window around 400 could return an empty range,
    // so a precursor genuinely inside the isolation window was never extracted in
    // any scan of that window for the whole run.
    let dir = unique_dir("nan_pmz");
    let (p, f) = build_lib_values(&dir, vec![400.0, f64::NAN], vec![200.1, 250.5]);
    // `unwrap_err` would require Debug on Library, which is a large SoA type.
    let err = match Library::load_for_stage(&p, &f, None, None, 8, true) {
        Ok(_) => panic!("a non-finite library value must be rejected at load"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("precursor_mz"), "{err}");
    assert!(err.contains("non-finite"), "{err}");
    assert!(
        err.contains("row 1"),
        "should name the offending row: {err}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn non_finite_fragment_mz_is_rejected() {
    // An infinite fragment m/z used to collapse the fragment index's whole m/z range
    // to a two-Da placeholder, clamping every real fragment into one bin and turning
    // the +/-1 probe into a linear scan of the entire posting list per peak: no error,
    // no wrong answer, an unbounded hang.
    let dir = unique_dir("inf_frag");
    let (p, f) = build_lib_values(&dir, vec![400.0, 500.0], vec![200.1, f64::INFINITY]);
    // `unwrap_err` would require Debug on Library, which is a large SoA type.
    let err = match Library::load_for_stage(&p, &f, None, None, 8, true) {
        Ok(_) => panic!("a non-finite library value must be rejected at load"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("'mz'"), "{err}");
    assert!(err.contains("non-finite"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn finite_library_still_loads() {
    // Guard against the finiteness pass rejecting a valid library.
    let dir = unique_dir("ok");
    let (p, f) = build_lib_values(&dir, vec![400.0, 500.0], vec![200.1, 250.5]);
    let lib = Library::load_for_stage(&p, &f, None, None, 8, true).unwrap();
    assert_eq!(lib.n_candidates(), 2);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn non_positive_charge_is_rejected() {
    // `ISOTOPE_SPACING / z` divides by charge in three places in extract, so a 0
    // collapses every isotope channel onto one m/z. A NULL in an integer column used
    // to decode as the raw buffer value -- in practice 0 -- so an imported library
    // with a missing charge produced exactly that, silently.
    let dir = unique_dir("bad_charge");
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("prec.parquet").to_str().unwrap().to_string();
    let f = dir.join("frag.parquet").to_str().unwrap().to_string();
    write_table(
        &p,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1]),
            Col::U32("peptidoform_id".into(), vec![0, 1]),
            Col::U32("base_peptide_id".into(), vec![0, 1]),
            Col::Str(
                "peptidoform".into(),
                vec!["PEPTIDEK".into(), "SAMPLER".into()],
            ),
            Col::I32("charge".into(), vec![2, 0]),
            Col::F64("precursor_mz".into(), vec![400.0, 500.0]),
            Col::F32("predicted_irt".into(), vec![10.0, 20.0]),
            Col::Str("label".into(), vec!["target".into(), "decoy".into()]),
            Col::Str("protein".into(), vec!["P1".into(), "P2".into()]),
            Col::I32("n_fragments".into(), vec![1, 1]),
        ],
    )
    .unwrap();
    write_table(
        &f,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1]),
            Col::F64("mz".into(), vec![200.1, 250.5]),
            Col::F32("predicted_intensity".into(), vec![1.0, 0.9]),
            Col::Str("name".into(), vec!["b2".into(), "y3".into()]),
            Col::Str("ion_type".into(), vec!["b".into(), "y".into()]),
            Col::I32("ordinal".into(), vec![2, 3]),
            Col::I32("frag_charge".into(), vec![1, 1]),
        ],
    )
    .unwrap();
    let err = match Library::load_for_stage(&p, &f, None, None, 8, true) {
        Ok(_) => panic!("charge 0 must be rejected at load"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("'charge'"), "{err}");
    assert!(err.contains("row 1"), "should name the row: {err}");
    std::fs::remove_dir_all(&dir).ok();
}

/// A two-candidate library whose string columns are the caller's, for the two
/// empty-string cases below.
fn library_with(
    dir: &std::path::Path,
    peptidoforms: [&str; 2],
    proteins: [&str; 2],
) -> (String, String) {
    std::fs::create_dir_all(dir).unwrap();
    let p = dir.join("prec.parquet").to_str().unwrap().to_string();
    let f = dir.join("frag.parquet").to_str().unwrap().to_string();
    write_table(
        &p,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1]),
            Col::U32("peptidoform_id".into(), vec![0, 1]),
            Col::U32("base_peptide_id".into(), vec![0, 1]),
            Col::Str(
                "peptidoform".into(),
                vec![peptidoforms[0].into(), peptidoforms[1].into()],
            ),
            Col::I32("charge".into(), vec![2, 2]),
            Col::F64("precursor_mz".into(), vec![400.0, 500.0]),
            Col::F32("predicted_irt".into(), vec![10.0, 20.0]),
            Col::Str("label".into(), vec!["target".into(), "decoy".into()]),
            Col::Str(
                "protein".into(),
                vec![proteins[0].into(), proteins[1].into()],
            ),
            Col::I32("n_fragments".into(), vec![1, 1]),
        ],
    )
    .unwrap();
    write_table(
        &f,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1]),
            Col::F64("mz".into(), vec![200.1, 250.5]),
            Col::F32("predicted_intensity".into(), vec![1.0, 0.9]),
            Col::Str("name".into(), vec!["b2".into(), "y3".into()]),
            Col::Str("ion_type".into(), vec!["b".into(), "y".into()]),
            Col::I32("ordinal".into(), vec![2, 3]),
            Col::I32("frag_charge".into(), vec![1, 1]),
        ],
    )
    .unwrap();
    (p, f)
}

/// A two-candidate library whose `candidate_id` and `label` columns are the caller's,
/// for the two streaming-validated columns below.
fn library_ids_labels(dir: &std::path::Path, ids: [u32; 2], labels: [&str; 2]) -> (String, String) {
    std::fs::create_dir_all(dir).unwrap();
    let p = dir.join("prec.parquet").to_str().unwrap().to_string();
    let f = dir.join("frag.parquet").to_str().unwrap().to_string();
    write_table(
        &p,
        vec![
            Col::U32("candidate_id".into(), ids.to_vec()),
            Col::U32("peptidoform_id".into(), vec![0, 1]),
            Col::U32("base_peptide_id".into(), vec![0, 1]),
            Col::Str(
                "peptidoform".into(),
                vec!["PEPTIDEK".into(), "SAMPLER".into()],
            ),
            Col::I32("charge".into(), vec![2, 2]),
            Col::F64("precursor_mz".into(), vec![400.0, 500.0]),
            Col::F32("predicted_irt".into(), vec![10.0, 20.0]),
            Col::Str(
                "label".into(),
                vec![labels[0].to_string(), labels[1].to_string()],
            ),
            Col::Str("protein".into(), vec!["P1".into(), "P2".into()]),
        ],
    )
    .unwrap();
    write_table(
        &f,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1]),
            Col::F64("mz".into(), vec![200.1, 250.5]),
            Col::F32("predicted_intensity".into(), vec![1.0, 0.9]),
            Col::Str("name".into(), vec!["b2".into(), "y3".into()]),
        ],
    )
    .unwrap();
    (p, f)
}

/// The `label` column is read as a boolean per row instead of a `String` per row (203M
/// heap blocks and ~6.5 GB on the full library, to set one bit each). The bit must be
/// exactly what `label[c] == "decoy"` produced, and an unexpected value must still be
/// refused by `fdr::validate_labels`'s rule and message.
#[test]
fn the_label_column_becomes_the_boolean_it_always_meant() {
    let dir = unique_dir("label_bool");
    let (p, f) = library_ids_labels(&dir, [0, 1], ["target", "decoy"]);
    let lib = Library::load_for_stage(&p, &f, None, None, 8, false).unwrap();
    assert_eq!(lib.is_decoy.clone(), vec![false, true]);
    // Reversed, so a constant-false or index-shifted read cannot pass both cases.
    let (p2, f2) = library_ids_labels(&unique_dir("label_bool2"), [0, 1], ["decoy", "target"]);
    let lib2 = Library::load_for_stage(&p2, &f2, None, None, 8, false).unwrap();
    assert_eq!(lib2.is_decoy.clone(), vec![true, false]);
    std::fs::remove_dir_all(&dir).ok();
    std::fs::remove_dir_all(unique_dir("label_bool2")).ok();
}

#[test]
fn an_unknown_label_is_still_refused_by_name() {
    let dir = unique_dir("label_bad");
    let (p, f) = library_ids_labels(&dir, [0, 1], ["target", "REVERSE"]);
    let err = match Library::load_for_stage(&p, &f, None, None, 8, false) {
        Ok(_) => panic!("an unknown label must be rejected at load"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("unknown PSM label"), "{err}");
    assert!(err.contains("REVERSE"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}

/// `candidate_id` is verified in a streaming pass and never held (4 B per precursor,
/// 812 MB on the full library, live for the whole fragment load). The check itself is
/// unchanged: row-aligned or refused, naming the row.
#[test]
fn a_non_contiguous_candidate_id_is_rejected_with_the_row() {
    let dir = unique_dir("cid_gap");
    let (p, f) = library_ids_labels(&dir, [0, 2], ["target", "decoy"]);
    let err = match Library::load_for_stage(&p, &f, None, None, 8, false) {
        Ok(_) => panic!("a non-contiguous candidate_id must be rejected at load"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("contiguous range"), "{err}");
    assert!(
        err.contains("row 1"),
        "should name the offending row: {err}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// A range load checks the ids against the FILE row, not the local one, and the
/// streaming check must keep that: local id c is file row c + offset.
#[test]
fn the_streamed_id_check_uses_the_file_row_for_a_range_load() {
    let dir = std::env::temp_dir().join(format!("mumdia_index_cidspan_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (p, f) = build_six_lib(&dir, "cidspan", &[0, 1, 2, 3, 4, 5]);
    // Rows 1..4 carry file ids 1, 2, 3; the load accepts them against offset 1.
    let part = load_range(&p, &f, 440.0, 530.0).unwrap();
    assert_eq!(part.n_candidates(), 3);
    // Local ids are positions, so what pins the span is that local 0..3 hold file rows
    // 1..4: their base peptide ids are 21, 22, 23, and the offset records row 1.
    assert_eq!(part.base_peptide_id, vec![21, 22, 23]);
    assert_eq!(part.global_offset, 1);
}

/// `prec_mz` is now the moved `precursor_mz` column rather than a second copy of it.
/// It must still be exactly the per-candidate value, since `candidate_range` and the
/// fragment index both index it by candidate id.
#[test]
fn prec_mz_is_the_per_candidate_precursor_mz() {
    let dir = std::env::temp_dir().join(format!("mumdia_index_precmz_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (p, f) = build_six_lib(&dir, "precmz", &[0, 1, 2, 3, 4, 5]);
    let lib = Library::load_for_stage(&p, &f, None, None, 8, false).unwrap();
    assert_eq!(lib.prec_mz.len(), lib.n_candidates());
    for c in 0..lib.n_candidates() {
        assert_eq!(lib.prec_mz[c], lib.cand(c as u32).precursor_mz);
    }
    assert_eq!(
        lib.prec_mz.to_vec(),
        vec![400.0, 450.0, 500.0, 520.0, 600.0, 650.0]
    );
    // The same holds for a band, whose `prec_mz` is the band's slice of the column.
    let part = load_range(&p, &f, 440.0, 530.0).unwrap();
    assert_eq!(part.prec_mz.to_vec(), vec![450.0, 500.0, 520.0]);
    for c in 0..part.n_candidates() {
        assert_eq!(part.prec_mz[c], part.cand(c as u32).precursor_mz);
    }
}

/// The m/z-only load keeps `frag_mz` byte for byte and none of the rest of the fragment
/// payload, because the seed's mass recalibration still walks every library fragment
/// m/z.
#[test]
fn the_mz_only_load_keeps_every_fragment_mz() {
    let dir = std::env::temp_dir().join(format!("mumdia_index_release_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (p, f) = build_six_lib(&dir, "release", &[0, 1, 2, 3, 4, 5]);
    let lib = Library::load_for_stage(&p, &f, None, None, 8, false).unwrap();
    assert!(!lib.fragment_payload_released());
    // On a full load the two accessors agree, which is what makes the m/z-only one a
    // drop-in for a stage that reads no payload.
    for c in 0..lib.n_candidates() {
        assert_eq!(lib.cand_frags(c as u32).0, lib.cand_frag_mz(c as u32));
    }
    let mz_only = Library::load_mz_only_for_stage(&p, &f, None, None).unwrap();
    assert!(mz_only.fragment_payload_released());
    assert!(mz_only.frag_int.is_empty() && mz_only.frag_name_id.is_empty());
    for c in 0..lib.n_candidates() {
        assert_eq!(mz_only.cand_frag_mz(c as u32), lib.cand_frag_mz(c as u32));
    }
}

/// A library without its payload must fail loudly rather than hand back a short or stale
/// slice: `cand_frags` is what extract reads predicted intensities through.
#[test]
#[should_panic(expected = "loaded without its fragment payload")]
fn cand_frags_without_the_payload_panics_instead_of_lying() {
    let dir = std::env::temp_dir().join(format!("mumdia_index_relpanic_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (p, f) = build_six_lib(&dir, "relpanic", &[0, 1, 2, 3, 4, 5]);
    let lib = Library::load_mz_only_for_stage(&p, &f, None, None).unwrap();
    let _ = lib.cand_frags(0);
}

#[test]
fn an_empty_protein_loads_as_the_unassigned_group() {
    // DIA-NN leaves the protein empty for peptides it did not map (the iRT-kit
    // standards), so every real DIA-NN library carries a few dozen such rows. They
    // load, named rather than anonymous: an empty protein would have silently joined
    // every such candidate into one group, and refusing the library served nobody.
    let dir = unique_dir("empty_protein");
    let (p, f) = library_with(&dir, ["PEPTIDEK", "SAMPLER"], ["P1", ""]);
    let lib = Library::load_for_stage(&p, &f, None, None, 8, true)
        .expect("an empty protein is not a load error");
    assert_eq!(lib.protein(0), "P1");
    assert_eq!(lib.protein(1), "UNASSIGNED");
    std::fs::remove_dir_all(&dir).ok();
}

/// The library holds its precursor fields as columns (peptidoform arena, interned
/// protein, CSR fragment offsets) instead of one struct per candidate. Every field of
/// every candidate must still be the table's value for that row, including a protein
/// that repeats (interned once), a blank protein (renamed on the dictionary) and a
/// literal `UNASSIGNED` next to it.
#[test]
fn the_columnar_library_holds_every_precursor_field_of_the_table() {
    let dir = unique_dir("columnar");
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("prec.parquet").to_str().unwrap().to_string();
    let f = dir.join("frag.parquet").to_str().unwrap().to_string();
    let prots = ["P9", "P1", "P9", " ", "UNASSIGNED", "P1"];
    let pforms = ["AAK", "C[Carbamidomethyl]DK", "EEK", "FFK", "GGK", "HHHHK"];
    write_table(
        &p,
        vec![
            Col::U32("candidate_id".into(), (0..6).collect()),
            Col::U32("peptidoform_id".into(), vec![7, 7, 8, 8, 9, 9]),
            Col::U32("base_peptide_id".into(), vec![3, 3, 4, 4, 5, 5]),
            Col::Str(
                "peptidoform".into(),
                pforms.iter().map(|s| s.to_string()).collect(),
            ),
            Col::I32("charge".into(), vec![2, 3, 2, 4, 1, 2]),
            Col::F64(
                "precursor_mz".into(),
                vec![400.0, 410.5, 420.25, 430.0, 440.0, 450.0],
            ),
            Col::F32(
                "predicted_irt".into(),
                vec![1.5, -2.0, 3.25, 0.0, 9.0, 12.0],
            ),
            Col::Str(
                "label".into(),
                (0..6)
                    .map(|i| if i % 2 == 0 { "target" } else { "decoy" }.to_string())
                    .collect(),
            ),
            Col::Str(
                "protein".into(),
                prots.iter().map(|s| s.to_string()).collect(),
            ),
        ],
    )
    .unwrap();
    // Uneven fragment counts, so the CSR offsets are not a constant stride.
    let counts = [1usize, 3, 0, 2, 4, 1];
    let cid: Vec<u32> = (0..6u32)
        .flat_map(|c| std::iter::repeat_n(c, counts[c as usize]))
        .collect();
    let n = cid.len();
    write_table(
        &f,
        vec![
            Col::U32("candidate_id".into(), cid),
            Col::F64("mz".into(), (0..n).map(|i| 100.0 + i as f64).collect()),
            Col::F32("predicted_intensity".into(), vec![1.0; n]),
            Col::Str("name".into(), vec!["y1".to_string(); n]),
        ],
    )
    .unwrap();
    let lib = Library::load_for_stage(&p, &f, None, None, 8, false).unwrap();
    assert_eq!(lib.n_candidates(), 6);
    let mut start = 0usize;
    for c in 0..6u32 {
        let i = c as usize;
        let v = lib.cand(c);
        assert_eq!(v.peptidoform, pforms[i]);
        assert_eq!(lib.peptidoform(c), pforms[i]);
        let want_prot = if prots[i].trim().is_empty() {
            "UNASSIGNED"
        } else {
            prots[i]
        };
        assert_eq!(v.protein, want_prot);
        assert_eq!(v.base_peptide_id, [3, 3, 4, 4, 5, 5][i]);
        assert_eq!(v.charge, [2, 3, 2, 4, 1, 2][i]);
        assert_eq!(
            v.precursor_mz,
            [400.0, 410.5, 420.25, 430.0, 440.0, 450.0][i]
        );
        assert_eq!(
            v.predicted_irt.to_bits(),
            [1.5f32, -2.0, 3.25, 0.0, 9.0, 12.0][i].to_bits()
        );
        assert_eq!(v.is_decoy, i % 2 == 1);
        assert_eq!(lib.frag_range(c), start..start + counts[i]);
        let want_mz: Vec<f32> = (start..start + counts[i])
            .map(|k| (100.0 + k as f64) as f32)
            .collect();
        assert_eq!(lib.cand_frag_mz(c), &want_mz[..]);
        start += counts[i];
    }
    assert_eq!(lib.frag_offsets, vec![0, 1, 4, 4, 6, 10, 11]);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn an_empty_peptidoform_is_rejected() {
    // Unlike the protein, an empty peptidoform has no meaning at all: it cannot be
    // parsed into residues, so the accessor's NULL rejection is extended to the
    // explicitly empty string.
    let dir = unique_dir("empty_peptidoform");
    let (p, f) = library_with(&dir, ["PEPTIDEK", ""], ["P1", "P2"]);
    let err = match Library::load_for_stage(&p, &f, None, None, 8, true) {
        Ok(_) => panic!("an empty peptidoform must be rejected at load"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("'peptidoform'"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
}

/// The seed's m/z-only library holds exactly the full load's precursor columns, CSR
/// offsets and fragment m/z, and no payload, for whole, range and band loads over
/// ascending and shuffled tables in one and in many parts.
#[test]
fn the_mz_only_library_is_the_full_library_without_its_payload() {
    let dir = unique_dir("mz_only");
    std::fs::create_dir_all(&dir).unwrap();
    let (p, _) = build_six_lib(&dir, "mzonly", &[0, 1, 2, 3, 4, 5]);
    for order in ["ascending", "shuffled"] {
        for rg in [3usize, 1 << 20] {
            // The six-candidate precursor table, so the fragment ids stay below 6.
            let f = dir
                .join(format!("frag_mzonly_{order}_{rg}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            write_parts_fragments(&f, 6, order, rg);
            let pairs: Vec<(Library, Library)> = vec![
                (
                    Library::load_for_stage(&p, &f, None, None, 8, false).unwrap(),
                    Library::load_mz_only_for_stage(&p, &f, None, None).unwrap(),
                ),
                (
                    {
                        let band = dir.join("mzonly_band.parquet");
                        let band = band.to_str().unwrap().to_string();
                        crate::groups::write_band_slice(&p, 2, 3, &band).unwrap();
                        Library::load_for_stage(&band, &f, Some(2), None, 8, false).unwrap()
                    },
                    {
                        let band = dir.join("mzonly_band.parquet");
                        let band = band.to_str().unwrap().to_string();
                        Library::load_mz_only_for_stage(&band, &f, Some(2), None).unwrap()
                    },
                ),
            ];
            for (full, mz) in &pairs {
                let what = format!("{order} rg={rg}");
                assert_eq!(mz.n_candidates(), full.n_candidates(), "{what}");
                assert_eq!(mz.frag_offsets, full.frag_offsets, "{what}: offsets");
                assert_eq!(
                    mz.frag_mz.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    full.frag_mz.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{what}: frag_mz"
                );
                assert_eq!(mz.prec_mz, full.prec_mz, "{what}: prec_mz");
                assert_eq!(mz.global_offset, full.global_offset, "{what}: offset");
                for c in 0..full.n_candidates() as u32 {
                    let (a, b) = (mz.cand(c), full.cand(c));
                    assert_eq!(
                        (a.peptidoform, a.protein, a.charge, a.is_decoy),
                        (b.peptidoform, b.protein, b.charge, b.is_decoy),
                        "{what}: candidate {c}"
                    );
                    assert_eq!(a.predicted_irt.to_bits(), b.predicted_irt.to_bits());
                    assert_eq!(a.base_peptide_id, b.base_peptide_id);
                }
                assert!(mz.frag_int.is_empty() && mz.frag_name_id.is_empty());
                assert!(mz.frag_name_dict.is_empty());
                if !mz.frag_mz.is_empty() {
                    assert!(mz.fragment_payload_released(), "{what}");
                }
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Validation parity of the m/z-only load: it reads and checks the payload columns as
/// the full load does and only discards them, so every library the full load (extract's)
/// refuses, the seed refuses with the same message. That includes the per-VALUE faults
/// of the payload (a NULL or NaN intensity, a NULL name, more distinct names than the
/// u16 id holds), which the seed used to leave to extract, after the DeepLC step that
/// runs between the two.
#[test]
fn the_mz_only_load_refuses_every_library_the_full_load_refuses() {
    use arrow::array::{Float32Array, Float64Array, Int32Array, StringArray, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    let dir = unique_dir("mz_only_validation");
    std::fs::create_dir_all(&dir).unwrap();
    let (p, _) = library_with(&dir, ["PEPTIDEK", "SAMPLER"], ["P1", "P2"]);
    // One fragment table per fault, written column by column so each can be missing,
    // mistyped or poisoned.
    let write = |tag: &str, fault: &str| -> String {
        let f = dir
            .join(format!("{tag}.parquet"))
            .to_str()
            .unwrap()
            .to_string();
        let mut fields = Vec::new();
        let mut cols: Vec<ArrayRef> = Vec::new();
        fields.push(Field::new("candidate_id", DataType::UInt32, true));
        cols.push(std::sync::Arc::new(UInt32Array::from(
            if fault == "null_cid" {
                vec![Some(0u32), None]
            } else {
                vec![Some(0u32), Some(1)]
            },
        )));
        fields.push(Field::new("mz", DataType::Float64, true));
        cols.push(std::sync::Arc::new(Float64Array::from(
            if fault == "nan_mz" {
                vec![200.1, f64::NAN]
            } else {
                vec![200.1, 250.5]
            },
        )));
        match fault {
            "no_int" => {}
            "int_f64" => {
                fields.push(Field::new("predicted_intensity", DataType::Float64, true));
                cols.push(std::sync::Arc::new(Float64Array::from(vec![1.0, 0.9])));
            }
            _ => {
                fields.push(Field::new("predicted_intensity", DataType::Float32, true));
                cols.push(std::sync::Arc::new(Float32Array::from(match fault {
                    "null_int" => vec![Some(1.0f32), None],
                    "nan_int" => vec![Some(1.0f32), Some(f32::NAN)],
                    _ => vec![Some(1.0f32), Some(0.9)],
                })));
            }
        }
        match fault {
            "no_name" => {}
            "name_i32" => {
                fields.push(Field::new("name", DataType::Int32, true));
                cols.push(std::sync::Arc::new(Int32Array::from(vec![2, 3])));
            }
            _ => {
                fields.push(Field::new("name", DataType::Utf8, true));
                cols.push(std::sync::Arc::new(StringArray::from(
                    if fault == "null_name" {
                        vec![Some("b2"), None]
                    } else {
                        vec![Some("b2"), Some("y3")]
                    },
                )));
            }
        }
        let schema = std::sync::Arc::new(Schema::new(fields));
        let batch = arrow::record_batch::RecordBatch::try_new(schema.clone(), cols).unwrap();
        mumdia_io::table::write_batches(&f, schema, &[batch]).unwrap();
        f
    };
    let full = |f: &str| {
        Library::load_for_stage(&p, f, None, None, 8, false)
            .err()
            .map(|e| format!("{e:#}"))
    };
    let mz = |f: &str| {
        Library::load_mz_only_for_stage(&p, f, None, None)
            .err()
            .map(|e| format!("{e:#}"))
    };
    // The table without a fault loads both ways.
    let ok = write("ok", "none");
    assert!(full(&ok).is_none() && mz(&ok).is_none());
    // Schema faults, faults in the columns the seed stores, and faults in the payload
    // it discards: the same refusal for every one.
    for fault in [
        "no_int",
        "no_name",
        "int_f64",
        "name_i32",
        "null_cid",
        "nan_mz",
        "null_int",
        "nan_int",
        "null_name",
    ] {
        let f = write(fault, fault);
        let (a, b) = (full(&f), mz(&f));
        assert!(a.is_some(), "{fault}: the full load must refuse it");
        assert_eq!(
            a, b,
            "{fault}: the m/z-only load must refuse it the same way"
        );
    }
    // The name limit, on the serial and the parted pass: one name more than the u16 id
    // holds, over the two candidates, in row groups small enough to be cut into parts.
    let many = dir.join("many_names.parquet").to_str().unwrap().to_string();
    let n = u16::MAX as usize + 2;
    let mut w = TableWriter::new(&many).with_row_group_rows(4096);
    w.write_cols(vec![
        Col::U32(
            "candidate_id".into(),
            (0..n).map(|i| (i * 2 / n) as u32).collect(),
        ),
        Col::F64(
            "mz".into(),
            (0..n).map(|i| 150.0 + i as f64 * 1e-3).collect(),
        ),
        Col::F32("predicted_intensity".into(), vec![1.0; n]),
        Col::Str("name".into(), (0..n).map(|i| format!("n{i}")).collect()),
    ])
    .unwrap();
    w.close().unwrap();
    let (a, b) = (full(&many), mz(&many));
    assert!(
        a.as_deref()
            .is_some_and(|e| e.contains("distinct fragment names")),
        "the full load must refuse the name limit: {a:?}"
    );
    assert_eq!(
        a, b,
        "the m/z-only load must refuse the name limit the same way"
    );
    for parts in [1usize, 4] {
        let e = load_fragments(&many, 0, 2, false, parts, false)
            .err()
            .map(|e| format!("{e:#}"));
        assert!(
            e.as_deref()
                .is_some_and(|e| e.contains("distinct fragment names")),
            "{parts} parts, m/z only: {e:?}"
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn compact_precursor_columns_support_large_charge_and_bitset_boundaries() {
    use arrow::array::{
        DictionaryArray, Float32Array, Float64Array, Int32Array, StringArray, UInt32Array,
    };
    use arrow::datatypes::{DataType, Field, Int32Type, Schema};
    let dir = unique_dir("compact_prec");
    std::fs::create_dir_all(&dir).unwrap();

    // ChargeCol::U8 vs ChargeCol::I32 and precursor_bytes() delta.
    let mk_charge_lib = |tag: &str, charges: Vec<i32>| -> Library {
        let n = charges.len();
        let p = dir
            .join(format!("prec_{tag}.parquet"))
            .to_str()
            .unwrap()
            .to_string();
        let f = dir
            .join(format!("frag_{tag}.parquet"))
            .to_str()
            .unwrap()
            .to_string();
        write_table(
            &p,
            vec![
                Col::U32("candidate_id".into(), (0..n as u32).collect()),
                Col::U32("peptidoform_id".into(), (0..n as u32).collect()),
                Col::U32("base_peptide_id".into(), (0..n as u32).collect()),
                Col::Str(
                    "peptidoform".into(),
                    (0..n).map(|i| format!("PEPTIDE{i}K")).collect(),
                ),
                Col::I32("charge".into(), charges),
                Col::F64(
                    "precursor_mz".into(),
                    (0..n).map(|i| 400.0 + i as f64).collect(),
                ),
                Col::F32("predicted_irt".into(), vec![10.0; n]),
                Col::Str(
                    "label".into(),
                    (0..n)
                        .map(|i| {
                            if i.is_multiple_of(2) {
                                "target"
                            } else {
                                "decoy"
                            }
                            .to_string()
                        })
                        .collect(),
                ),
                Col::Str("protein".into(), vec!["P1".to_string(); n]),
            ],
        )
        .unwrap();
        write_table(
            &f,
            vec![
                Col::U32("candidate_id".into(), (0..n as u32).collect()),
                Col::F64("mz".into(), (0..n).map(|i| 200.0 + i as f64).collect()),
                Col::F32("predicted_intensity".into(), vec![1.0; n]),
                Col::Str("name".into(), vec!["y1".to_string(); n]),
            ],
        )
        .unwrap();
        Library::load_for_stage(&p, &f, None, None, 8, false).unwrap()
    };

    let lib_u8 = mk_charge_lib("u8", vec![1, 2, 255]);
    assert!(matches!(lib_u8.charge, ChargeCol::U8(_)));
    assert_eq!(lib_u8.charge, vec![1, 2, 255]);
    for (i, &want) in [1, 2, 255].iter().enumerate() {
        assert_eq!(lib_u8.charge[i], want);
        assert_eq!(lib_u8.charge(i as u32), want);
        assert_eq!(lib_u8.cand(i as u32).charge, want);
    }

    let lib_i32 = mk_charge_lib("i32", vec![1, 256, 500]);
    assert!(matches!(lib_i32.charge, ChargeCol::I32(_)));
    assert_eq!(lib_i32.charge, vec![1, 256, 500]);
    for (i, &want) in [1, 256, 500].iter().enumerate() {
        assert_eq!(lib_i32.charge[i], want);
        assert_eq!(lib_i32.charge(i as u32), want);
        assert_eq!(lib_i32.cand(i as u32).charge, want);
    }
    assert!(lib_u8.precursor_bytes() < lib_i32.precursor_bytes());
    assert_eq!(lib_u8.charge.bytes() + 9, lib_i32.charge.bytes());

    // DecoyBits word-boundary coverage.
    for len in [0usize, 1, 63, 64, 65, 127, 128, 130] {
        let bools: Vec<bool> = (0..len).map(|i| (i * 7 + 3) % 5 < 2).collect();
        let mut bits = DecoyBits::with_capacity(len);
        for &b in &bools {
            bits.push(b);
        }
        assert_eq!(bits.len(), len);
        assert_eq!(bits.is_empty(), len == 0);
        assert_eq!(bits, bools);
        let want_ones = bools.iter().filter(|&&b| b).count();
        assert_eq!(bits.count_ones(), want_ones, "len={len}");
        for (i, &b) in bools.iter().enumerate() {
            assert_eq!(bits.get(i), b, "len={len} i={i}");
            assert_eq!(bits[i], b, "len={len} i={i}");
        }
        assert_eq!(bits.bytes(), len.div_ceil(64) * 8);
    }

    // Dictionary and plain `label` encoding parity (including unused invalid dict entry).
    let n_lbl = 130usize;
    let bools: Vec<bool> = (0..n_lbl).map(|i| i % 3 == 1).collect();
    for enc in ["dictionary", "plain"] {
        let lp = dir
            .join(format!("labels_{enc}.parquet"))
            .to_str()
            .unwrap()
            .to_string();
        let schema = std::sync::Arc::new(Schema::new(vec![Field::new(
            "label",
            DataType::Utf8,
            false,
        )]));
        let labels: Vec<&str> = bools
            .iter()
            .map(|&d| if d { "decoy" } else { "target" })
            .collect();
        let batch = arrow::record_batch::RecordBatch::try_new(
            schema.clone(),
            vec![std::sync::Arc::new(StringArray::from(labels))],
        )
        .unwrap();
        let mut props = parquet::file::properties::WriterProperties::builder();
        if enc == "plain" {
            props = props.set_dictionary_enabled(false);
        }
        let file = std::fs::File::create(&lp).unwrap();
        let mut w =
            parquet::arrow::ArrowWriter::try_new(file, schema, Some(props.build())).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();
        let t = TableFile::open(&lp).unwrap();
        let got = read_is_decoy(&t, &lp).unwrap();
        assert_eq!(got, bools, "enc={enc}");
        assert_eq!(
            got.count_ones(),
            bools.iter().filter(|&&b| b).count(),
            "enc={enc}"
        );
    }
    // Unused invalid dictionary entry (`"BOGUS"`) in an Arrow DictionaryArray written to Parquet.
    {
        let lp = dir
            .join("labels_unused_dict.parquet")
            .to_str()
            .unwrap()
            .to_string();
        let dict_vals = StringArray::from(vec!["target", "decoy", "BOGUS"]);
        let keys = Int32Array::from((0..n_lbl).map(|i| (i % 3 == 1) as i32).collect::<Vec<_>>());
        let dict_arr =
            DictionaryArray::<Int32Type>::try_new(keys, std::sync::Arc::new(dict_vals)).unwrap();
        let schema = std::sync::Arc::new(Schema::new(vec![Field::new(
            "label",
            dict_arr.data_type().clone(),
            false,
        )]));
        let batch = arrow::record_batch::RecordBatch::try_new(
            schema.clone(),
            vec![std::sync::Arc::new(dict_arr)],
        )
        .unwrap();
        mumdia_io::table::write_batches(&lp, schema, &[batch]).unwrap();
        let t = TableFile::open(&lp).unwrap();
        let got = read_is_decoy(&t, &lp).unwrap();
        assert_eq!(got, bools);
    }

    // `pform_offsets` narrow vs forced-wide parity.
    let pp = dir.join("pforms.parquet").to_str().unwrap().to_string();
    let schema = std::sync::Arc::new(Schema::new(vec![
        Field::new("candidate_id", DataType::UInt32, false),
        Field::new("peptidoform", DataType::Utf8, false),
        Field::new("charge", DataType::Int32, false),
        Field::new("precursor_mz", DataType::Float64, false),
        Field::new("predicted_irt", DataType::Float32, false),
    ]));
    let batch = arrow::record_batch::RecordBatch::try_new(
        schema.clone(),
        vec![
            std::sync::Arc::new(UInt32Array::from(vec![0, 1, 2])),
            std::sync::Arc::new(StringArray::from(vec!["AAK", "PEPTIDEK", "ZZZZZZR"])),
            std::sync::Arc::new(Int32Array::from(vec![2, 3, 2])),
            std::sync::Arc::new(Float64Array::from(vec![300.0, 400.0, 500.0])),
            std::sync::Arc::new(Float32Array::from(vec![1.0, 2.0, 3.0])),
        ],
    )
    .unwrap();
    mumdia_io::table::write_batches(&pp, schema, &[batch]).unwrap();
    let pt = TableFile::open(&pp).unwrap();
    let (off_n, data_n, emp_n) = read_peptidoforms(&pt, &pp).unwrap();
    let (off_w, data_w, emp_w) =
        crate::offsets::force_wide(|| read_peptidoforms(&pt, &pp).unwrap());
    assert!(!off_n.is_wide() && off_w.is_wide());
    assert!(off_n.iter().eq(off_w.iter()));
    assert_eq!(data_n, data_w);
    assert_eq!(emp_n, emp_w);
    assert!(emp_n.is_none());

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn fused_full_load_and_dict_seeding_match_serial_and_preserve_error_precedence() {
    use arrow::array::{Float32Array, Float64Array, Int32Array, StringArray, UInt32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    let dir = unique_dir("fused_full");
    std::fs::create_dir_all(&dir).unwrap();

    // Large full load (> FRAG_BATCH_ROWS) with rare late names appearing only in later parts.
    let n_rows = FRAG_BATCH_ROWS + 500;
    let n_cand = n_rows / 4 + 1;
    let base_vocab = ["b2", "y1", "y7", "b3", "y9^2"];
    let mut cid_asc = Vec::with_capacity(n_rows);
    let mut mz_asc = Vec::with_capacity(n_rows);
    let mut int_asc = Vec::with_capacity(n_rows);
    let mut names_asc: Vec<String> = Vec::with_capacity(n_rows);
    for r in 0..n_rows {
        cid_asc.push((r / 4) as u32);
        mz_asc.push(150.0 + (r % 17_000) as f64 * 0.1 + (r / 17_000) as f64 * 1e-4);
        int_asc.push((r % 1000) as f32 / 1000.0);
        let nm = if r == FRAG_BATCH_ROWS + 10 {
            "rare_late_a".to_string()
        } else if r == FRAG_BATCH_ROWS + 250 {
            "rare_late_b".to_string()
        } else {
            base_vocab[r % base_vocab.len()].to_string()
        };
        names_asc.push(nm);
    }

    let write_frag = |path: &str,
                      cid: &[u32],
                      mz: &[f64],
                      int: &[f32],
                      names: &[String],
                      enc: &str,
                      rg_rows: usize| {
        let schema = std::sync::Arc::new(Schema::new(vec![
            Field::new("candidate_id", DataType::UInt32, false),
            Field::new("mz", DataType::Float64, false),
            Field::new("predicted_intensity", DataType::Float32, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        let batch = arrow::record_batch::RecordBatch::try_new(
            schema.clone(),
            vec![
                std::sync::Arc::new(UInt32Array::from(cid.to_vec())),
                std::sync::Arc::new(Float64Array::from(mz.to_vec())),
                std::sync::Arc::new(Float32Array::from(int.to_vec())),
                std::sync::Arc::new(StringArray::from(names.to_vec())),
            ],
        )
        .unwrap();
        let mut props = parquet::file::properties::WriterProperties::builder()
            .set_max_row_group_row_count(Some(rg_rows));
        props = match enc {
            "dictionary" => props,
            "plain" => props.set_dictionary_enabled(false),
            "fallback" => props
                .set_dictionary_page_size_limit(16)
                .set_data_page_row_count_limit(256)
                .set_write_batch_size(256),
            other => panic!("unknown enc {other}"),
        };
        let file = std::fs::File::create(path).unwrap();
        let mut w =
            parquet::arrow::ArrowWriter::try_new(file, schema, Some(props.build())).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();
    };

    for enc in ["dictionary", "plain", "fallback"] {
        let f = dir
            .join(format!("frag_asc_{enc}.parquet"))
            .to_str()
            .unwrap()
            .to_string();
        write_frag(&f, &cid_asc, &mz_asc, &int_asc, &names_asc, enc, 4_096);
        for payload in [true, false] {
            let ser = load_fragments(&f, 0, n_cand, false, 1, payload).unwrap();
            for parts in [4usize, 16] {
                let par = load_fragments(&f, 0, n_cand, false, parts, payload).unwrap();
                let what = format!("asc enc={enc} payload={payload} parts={parts}");
                assert_eq!(par.frag_offsets, ser.frag_offsets, "{what}: offsets");
                assert_eq!(
                    par.frag_mz.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ser.frag_mz.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{what}: mz"
                );
                assert_eq!(
                    par.frag_int.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ser.frag_int.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{what}: int"
                );
                assert_eq!(par.frag_name_id, ser.frag_name_id, "{what}: name_id");
                assert_eq!(par.frag_name_dict, ser.frag_name_dict, "{what}: dict");
            }
            if payload {
                assert!(ser.frag_name_dict.iter().any(|s| s == "rare_late_a"));
                assert!(ser.frag_name_dict.iter().any(|s| s == "rare_late_b"));
            }
        }
    }

    // Unsorted (`shuffled` and `blocks`) full load parity across parts = 1, 4, 16.
    let small_n = 2_000usize;
    let small_cand = 400u32;
    for order in ["shuffled", "blocks"] {
        let f = dir
            .join(format!("frag_{order}.parquet"))
            .to_str()
            .unwrap()
            .to_string();
        write_parts_fragments(&f, small_cand, order, 128);
        for payload in [true, false] {
            let ser = load_fragments(&f, 0, small_cand as usize, false, 1, payload).unwrap();
            for parts in [4usize, 16] {
                let par =
                    load_fragments(&f, 0, small_cand as usize, false, parts, payload).unwrap();
                let what = format!("{order} payload={payload} parts={parts} (small_n={small_n})");
                assert_eq!(par.frag_offsets, ser.frag_offsets, "{what}: offsets");
                assert_eq!(
                    par.frag_mz.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ser.frag_mz.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{what}: mz"
                );
                assert_eq!(
                    par.frag_int.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ser.frag_int.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{what}: int"
                );
                assert_eq!(par.frag_name_id, ser.frag_name_id, "{what}: name_id");
                assert_eq!(par.frag_name_dict, ser.frag_name_dict, "{what}: dict");
            }
        }
    }

    // Multi-defect error precedence in `load_precursors`.
    let mk_bad_prec =
        |tag: &str, pmz: f64, irt: f32, charge: i32, pform: &str, cid1: u32| -> String {
            let p = dir
                .join(format!("bad_prec_{tag}.parquet"))
                .to_str()
                .unwrap()
                .to_string();
            write_table(
                &p,
                vec![
                    Col::U32("candidate_id".into(), vec![0, cid1]),
                    Col::U32("peptidoform_id".into(), vec![0, 1]),
                    Col::U32("base_peptide_id".into(), vec![0, 1]),
                    Col::Str("peptidoform".into(), vec!["PEPTIDEK".into(), pform.into()]),
                    Col::I32("charge".into(), vec![2, charge]),
                    Col::F64("precursor_mz".into(), vec![400.0, pmz]),
                    Col::F32("predicted_irt".into(), vec![10.0, irt]),
                    Col::Str("label".into(), vec!["target".into(), "decoy".into()]),
                    Col::Str("protein".into(), vec!["P1".into(), "P2".into()]),
                ],
            )
            .unwrap();
            p
        };
    let e1 = load_precursors(&mk_bad_prec("all", f64::NAN, f32::NAN, 0, "", 99), None, 0)
        .err()
        .unwrap()
        .to_string();
    assert!(e1.contains("precursor_mz"), "{e1}");
    let e2 = load_precursors(&mk_bad_prec("irt", 500.0, f32::NAN, 0, "", 99), None, 0)
        .err()
        .unwrap()
        .to_string();
    assert!(e2.contains("predicted_irt"), "{e2}");
    let e3 = load_precursors(&mk_bad_prec("chg", 500.0, 20.0, 0, "", 99), None, 0)
        .err()
        .unwrap()
        .to_string();
    assert!(e3.contains("charge"), "{e3}");
    let e4 = load_precursors(&mk_bad_prec("pform", 500.0, 20.0, 2, "", 99), None, 0)
        .err()
        .unwrap()
        .to_string();
    assert!(e4.contains("peptidoform"), "{e4}");

    // `check_u32_column` still rejects missing, mistyped, and nullable-with-NULL columns.
    let p_miss = dir.join("pfid_miss.parquet").to_str().unwrap().to_string();
    write_table(&p_miss, vec![Col::U32("other".into(), vec![0, 1])]).unwrap();
    let t = TableFile::open(&p_miss).unwrap();
    assert!(check_u32_column(&t, "peptidoform_id", &p_miss).is_err());

    let p_type = dir.join("pfid_type.parquet").to_str().unwrap().to_string();
    let s_i32 = std::sync::Arc::new(Schema::new(vec![Field::new(
        "peptidoform_id",
        DataType::Int32,
        false,
    )]));
    let b_i32 = arrow::record_batch::RecordBatch::try_new(
        s_i32.clone(),
        vec![std::sync::Arc::new(Int32Array::from(vec![0, 1]))],
    )
    .unwrap();
    mumdia_io::table::write_batches(&p_type, s_i32, &[b_i32]).unwrap();
    let t = TableFile::open(&p_type).unwrap();
    assert!(check_u32_column(&t, "peptidoform_id", &p_type)
        .unwrap_err()
        .to_string()
        .contains("not u32"));

    let p_null = dir.join("pfid_null.parquet").to_str().unwrap().to_string();
    let s_null = std::sync::Arc::new(Schema::new(vec![Field::new(
        "peptidoform_id",
        DataType::UInt32,
        true,
    )]));
    let b_null = arrow::record_batch::RecordBatch::try_new(
        s_null.clone(),
        vec![std::sync::Arc::new(UInt32Array::from(vec![Some(0), None]))],
    )
    .unwrap();
    mumdia_io::table::write_batches(&p_null, s_null.clone(), &[b_null]).unwrap();
    let t = TableFile::open(&p_null).unwrap();
    let err = format!(
        "{:#}",
        check_u32_column(&t, "peptidoform_id", &p_null).unwrap_err()
    );
    assert!(err.contains("NULL"), "{err}");

    let p_ok_opt = dir
        .join("pfid_ok_opt.parquet")
        .to_str()
        .unwrap()
        .to_string();
    let b_ok = arrow::record_batch::RecordBatch::try_new(
        s_null.clone(),
        vec![std::sync::Arc::new(UInt32Array::from(vec![
            Some(0),
            Some(1),
        ]))],
    )
    .unwrap();
    mumdia_io::table::write_batches(&p_ok_opt, s_null, &[b_ok]).unwrap();
    let t = TableFile::open(&p_ok_opt).unwrap();
    check_u32_column(&t, "peptidoform_id", &p_ok_opt).unwrap();

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn precursor_row_spans_from_matches_single_span_across_rg_boundaries() {
    let dir = unique_dir("spans_from");
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("prec.parquet").to_str().unwrap().to_string();
    // Duplicate m/z 500.0 spans RG boundary (rows 2, 3, 4, 5 across RGs of 3 rows).
    let mz = vec![
        400.0, 450.0, 500.0, 500.0, 500.0, 500.0, 510.0, 520.0, 530.0, 600.0, 650.0, 700.0,
    ];
    let n = mz.len();
    let mut w = TableWriter::new(&p).with_row_group_rows(3);
    w.write_cols(vec![
        Col::U32("candidate_id".into(), (0..n as u32).collect()),
        Col::F64("precursor_mz".into(), mz),
    ])
    .unwrap();
    w.close().unwrap();

    let pt = TableFile::open(&p).unwrap();
    let stats = pt.row_group_stats("precursor_mz").unwrap();
    assert!(mumdia_io::table::RowGroupStats::sorted_by_column(&stats));
    let ranges = vec![
        (300.0, 350.0), // empty below
        (400.0, 450.0), // single RG
        (500.0, 500.0), // duplicate m/z crossing RG 0->1
        (440.0, 660.0), // multi-RG with interior RGs
        (520.0, 510.0), // inverted mz_lo > mz_hi inside an RG
        (800.0, 900.0), // empty above
    ];
    let want: Vec<(usize, usize)> = ranges
        .iter()
        .map(|&(lo, hi)| Library::precursor_row_span(&p, lo, hi).unwrap())
        .collect();
    let got = Library::precursor_row_spans_from(&pt, &stats, &ranges).unwrap();
    assert_eq!(got, want);
    assert_eq!(got[2], (2, 4));
    assert_eq!(got[0], (0, 0));
    assert_eq!(got[5], (0, 0));
    assert_eq!(got[4].1, 0);
    assert!(Library::precursor_row_spans_from(&pt, &stats, &[])
        .unwrap()
        .is_empty());

    // Unsorted / missing-stats fallback agrees with `precursor_row_span`.
    let no_stats: Vec<mumdia_io::table::RowGroupStats> = stats
        .iter()
        .map(|s| mumdia_io::table::RowGroupStats {
            rows: s.rows,
            min: None,
            max: None,
        })
        .collect();
    let got_fb = Library::precursor_row_spans_from(&pt, &no_stats, &ranges).unwrap();
    assert_eq!(got_fb, want);

    // Non-ascending column inside a boundary RG still bails.
    let bad = dir.join("prec_bad.parquet").to_str().unwrap().to_string();
    write_table(
        &bad,
        vec![
            Col::U32("candidate_id".into(), vec![0, 1, 2]),
            Col::F64("precursor_mz".into(), vec![500.0, 490.0, 510.0]),
        ],
    )
    .unwrap();
    let bad_pt = TableFile::open(&bad).unwrap();
    let bad_stats = bad_pt.row_group_stats("precursor_mz").unwrap();
    assert!(Library::precursor_row_spans_from(&bad_pt, &bad_stats, &[(480.0, 520.0)]).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn write_band_slice_from_matches_write_band_slice_bytes() {
    let dir = unique_dir("slice_from");
    std::fs::create_dir_all(&dir).unwrap();
    let (p, _) = build_six_lib(&dir, "slice", &[0, 1, 2, 3, 4, 5]);
    let out_a = dir.join("a.parquet").to_str().unwrap().to_string();
    let out_b = dir.join("b.parquet").to_str().unwrap().to_string();
    let pt = TableFile::open(&p).unwrap();
    let na = crate::groups::write_band_slice(&p, 1, 4, &out_a).unwrap();
    let nb = crate::groups::write_band_slice_from(&pt, 1, 4, &out_b).unwrap();
    assert_eq!((na, nb), (4, 4));
    assert_eq!(
        std::fs::read(&out_a).unwrap(),
        std::fs::read(&out_b).unwrap()
    );
    let _ = std::fs::remove_dir_all(&dir);
}
