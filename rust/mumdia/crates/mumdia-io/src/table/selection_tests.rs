use super::*;

fn tmp(name: &str) -> String {
    let dir = std::env::temp_dir().join(format!("mumdia_table_select_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name).to_str().unwrap().to_string()
}

/// A footer key-value entry round-trips through both encoder paths (the capped writer
/// that plans its float encodings, and the uncapped one), next to the arrow schema the
/// writer adds, and the file content hash covers it.
#[test]
fn footer_metadata_round_trips_on_both_encoder_paths() {
    for (label, cap) in [("uncapped", None), ("capped", Some(4usize))] {
        let path = tmp(&format!("kv_{label}.parquet"));
        let cols = || {
            vec![
                Col::U32("id".into(), (0..10).collect()),
                Col::LargeListF32("trace".into(), (0..10).map(|i| vec![i as f32]).collect()),
            ]
        };
        let with = |v: &str| {
            let mut w = TableWriter::new(&path)
                .with_content_hash()
                .with_metadata("k", "old")
                .with_metadata("k", v);
            if let Some(c) = cap {
                w = w.with_row_group_rows(c);
            }
            w.write_cols(cols()).unwrap();
            w.close_hashed().unwrap()
        };
        let a = with("value one");
        let t = TableFile::open(&path).unwrap();
        assert_eq!(
            t.metadata_value("k").as_deref(),
            Some("value one"),
            "{label}"
        );
        assert_eq!(t.metadata_value("absent"), None);
        assert!(
            matches!(
                t.schema.field_with_name("trace").unwrap().data_type(),
                DataType::LargeList(_)
            ),
            "{label}: the arrow schema entry was lost"
        );
        assert_eq!(t.u32("id").unwrap(), (0..10).collect::<Vec<u32>>());
        let b = with("value two");
        assert_ne!(a.content_hash, b.content_hash, "{label}");
        let mut plain = TableWriter::new(&path);
        if let Some(c) = cap {
            plain = plain.with_row_group_rows(c);
        }
        plain.write_cols(cols()).unwrap();
        plain.close().unwrap();
        assert_eq!(TableFile::open(&path).unwrap().metadata_value("k"), None);
        std::fs::remove_file(&path).ok();
    }
}
