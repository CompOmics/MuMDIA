use super::*;
use arrow::array::{ArrayRef, Float32Array, Int32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::file::reader::{FileReader, SerializedFileReader};

#[test]
fn row_group_cap_splits_large_batches() {
    let dir = std::env::temp_dir().join(format!("mumdia_batch_writer_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("capped.parquet").to_string_lossy().to_string();
    let schema = Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int32, false),
        Field::new("x", DataType::Float32, false),
    ]));
    let n = 10_000usize;
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from((0..n as i32).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(Float32Array::from(vec![1.5f32; n])) as ArrayRef,
        ],
    )
    .unwrap();
    // One 10,000-row batch, groups capped at 3,000 rows: 3,000 + 3,000 + 3,000 + 1,000.
    let mut w = BatchWriter::with_row_group_rows(&path, schema, 3_000).unwrap();
    w.write(&batch).unwrap();
    assert_eq!(w.close().unwrap(), n as u64);
    let reader = SerializedFileReader::new(std::fs::File::open(&path).unwrap()).unwrap();
    let meta = reader.metadata();
    assert_eq!(meta.num_row_groups(), 4);
    assert_eq!(meta.row_group(0).num_rows(), 3_000);
    assert_eq!(meta.row_group(3).num_rows(), 1_000);
    let _ = std::fs::remove_dir_all(&dir);
}
