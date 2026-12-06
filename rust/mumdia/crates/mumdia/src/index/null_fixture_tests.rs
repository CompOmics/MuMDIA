use super::*;
use arrow::array::{Float32Array, Float64Array, Int32Array, StringArray, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use mumdia_io::table::{write_batches, write_table, Col};
use std::sync::Arc;

fn precursors(dir: &std::path::Path) -> String {
    let p = dir.join("prec.parquet").to_str().unwrap().to_string();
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
            Col::I32("n_fragments".into(), vec![1, 1]),
        ],
    )
    .unwrap();
    p
}

/// A two-row fragment table with one NULL in `null_in`.
fn fragments_with_null(dir: &std::path::Path, null_in: &str) -> String {
    let f = dir
        .join(format!("frag_{null_in}.parquet"))
        .to_str()
        .unwrap()
        .to_string();
    let cid = UInt32Array::from(if null_in == "candidate_id" {
        vec![Some(0u32), None]
    } else {
        vec![Some(0u32), Some(1)]
    });
    let mz = Float64Array::from(if null_in == "mz" {
        vec![Some(200.1), None]
    } else {
        vec![Some(200.1), Some(250.5)]
    });
    let inten = Float32Array::from(if null_in == "predicted_intensity" {
        vec![None, Some(0.9f32)]
    } else {
        vec![Some(1.0f32), Some(0.9)]
    });
    let name = StringArray::from(if null_in == "name" {
        vec![Some("b2"), None]
    } else {
        vec![Some("b2"), Some("y3")]
    });
    let schema = Arc::new(Schema::new(vec![
        Field::new("candidate_id", DataType::UInt32, true),
        Field::new("mz", DataType::Float64, true),
        Field::new("predicted_intensity", DataType::Float32, true),
        Field::new("name", DataType::Utf8, true),
        Field::new("ion_type", DataType::Utf8, false),
        Field::new("ordinal", DataType::Int32, false),
        Field::new("frag_charge", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(cid),
            Arc::new(mz),
            Arc::new(inten),
            Arc::new(name),
            Arc::new(StringArray::from(vec!["b", "y"])),
            Arc::new(Int32Array::from(vec![2, 3])),
            Arc::new(Int32Array::from(vec![1, 1])),
        ],
    )
    .unwrap();
    write_batches(&f, schema, &[batch]).unwrap();
    f
}

#[test]
fn a_null_in_any_required_fragment_column_is_refused_by_name() {
    // Before docs/29 #2 a NULL m/z or intensity loaded as NaN (the finiteness check
    // looked at physical buffers) and a NULL candidate_id attached the fragment to
    // candidate 0.
    let dir = std::env::temp_dir().join(format!("mumdia_index_nulls_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let p = precursors(&dir);
    for col in ["candidate_id", "mz", "predicted_intensity", "name"] {
        let f = fragments_with_null(&dir, col);
        let err = match Library::load_for_stage(&p, &f, None, None, 8, true) {
            Ok(_) => panic!("a NULL {col} must not load"),
            Err(e) => format!("{e:#}"),
        };
        assert!(err.contains(&format!("'{col}'")), "{col}: {err}");
        assert!(err.contains("NULL"), "{col}: {err}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
