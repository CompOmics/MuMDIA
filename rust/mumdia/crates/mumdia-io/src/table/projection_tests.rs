use super::*;

/// `read_cols` must return byte-identical data to `read` for the columns it selects.
/// Projection is a read-path optimisation; if it altered values, every stage that
/// adopts it would silently change results.
#[test]
fn read_cols_matches_read_for_selected_columns() {
    // Unique per process: a fixed name races when two `cargo test` runs share a
    // machine, which is the convention docs/14 states and four other test modules
    // already follow.
    let dir = std::env::temp_dir().join(format!("mumdia_projection_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("t.parquet");
    let p = path.to_str().unwrap();
    write_table(
        p,
        vec![
            Col::U32("id".into(), vec![1, 2, 3]),
            Col::F64("keep_f64".into(), vec![1.5, -2.25, f64::MIN_POSITIVE]),
            Col::Str(
                "keep_str".into(),
                vec!["a".into(), "".into(), "yz^2".into()],
            ),
            Col::F32("skip_me".into(), vec![9.0, 9.0, 9.0]),
            Col::ListF32("keep_list".into(), vec![vec![1.0, 2.0], vec![], vec![3.5]]),
        ],
    )
    .unwrap();

    let full = Table::read(p).unwrap();
    let proj = Table::read_cols(p, &["id", "keep_f64", "keep_str", "keep_list"]).unwrap();

    assert_eq!(full.nrows, proj.nrows);
    assert_eq!(full.u32("id").unwrap(), proj.u32("id").unwrap());
    assert_eq!(full.f64("keep_f64").unwrap(), proj.f64("keep_f64").unwrap());
    assert_eq!(full.str("keep_str").unwrap(), proj.str("keep_str").unwrap());
    assert_eq!(
        full.list_f32("keep_list").unwrap(),
        proj.list_f32("keep_list").unwrap()
    );
    // The unprojected column is absent, not silently zero-filled.
    assert!(proj.f32("skip_me").is_err());
    assert!(full.f32("skip_me").is_ok());
    std::fs::remove_file(p).ok();
}
