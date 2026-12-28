//! A small typed column/table layer over Arrow + Parquet so each stage writes
//! and reads its declared schema without hand-rolling RecordBatches.
//!
//! Tables are written as Parquet (SNAPPY), the open, self-describing interstage
//! format (docs/03_io_layer.md). Ion-mobility and other conditional columns are
//! nullable via the `Opt*` variants (docs/02_config_and_data_model.md
//! missing-value policy).

use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
#[cfg(test)]
use arrow::array::LargeListBuilder;
use arrow::array::{
    Array, ArrayRef, BooleanArray, Float32Array, Float32Builder, Float64Array, Int32Array,
    Int64Array, LargeListArray, ListArray, ListBuilder, StringArray, UInt32Array,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder, RowSelection,
    RowSelector,
};
use parquet::arrow::ArrowSchemaConverter;
#[cfg(test)]
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, LogicalType, Type as PhysicalType};
use parquet::column::writer::ColumnCloseResult;
use parquet::file::metadata::{PageIndexPolicy, ParquetMetaData, ParquetMetaDataReader};
use parquet::file::properties::WriterProperties;
use parquet::file::statistics::Statistics;
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::types::{ColumnPath, SchemaDescriptor};

use crate::codec::{codec_pool, ColumnEncoder};
pub use crate::publish::{
    publish_byte_copy, publish_byte_copy_hashed, publish_copy_of, AtomicPath, FileCopy,
};
pub use crate::report::Written;

/// The codec every artifact is written with. Snappy by default, which is what released
/// artifacts use and what the sidecars' pyarrow reads without configuration;
/// `MUMDIA_PARQUET_COMPRESSION=zstd` writes zstd instead. Both are read transparently,
/// whatever wrote them. It changes every artifact's bytes, so two runs compared by content
/// hash must agree on it.
///
/// zstd is a DISK-FOOTPRINT lever. This docstring used to call it a wall-clock lever
/// ("that much less to write on a run whose wall clock is disk-bound"), which the
/// measurement does not support: the write is not where it helps.
///
/// Measured through `bench_rewrite_a_real_artifact` on `out_aif02/chromatograms.parquet`
/// (1,028,155 rows), parquet-rs 59.3 at `ZstdLevel::default()` = 1, which is what this
/// function selects, both arms with the float dictionaries off (see [`writer_props`]):
/// snappy 171.6 MB against zstd 70.4 MB, -59%. So it more than halves the largest artifact.
/// Neither the write nor the read time is claimed in either direction: the whole spread
/// measured (write 6.7-7.0 s, read 3.9-4.3 s) is inside the run-to-run noise of repeats of
/// the IDENTICAL arm on this host, which is 10-20%, and each arm was a single shot.
///
/// Set it where the disk is the constraint -- a network share, OneDrive, a spinning disk,
/// or a run that is out of space -- and re-measure the decode there before assuming it is
/// free on slower storage than this. On footprint, be careful which baseline a ratio is
/// applied to: -59% is zstd against snappy with the float dictionaries ALREADY limited on
/// both sides. Against the pre-change dictionary-on snappy file (216.8 MB) the zstd one is
/// 70.4/216.8 = 32.5%, so the immuno run's 136 GB of band artifacts, measured before either
/// change, would land near 44 GB rather than 60 -- and only to the extent they compress
/// like a chromatogram table, which the wide feature and competed tables in that 136 GB
/// do not.
fn codec() -> Compression {
    match std::env::var("MUMDIA_PARQUET_COMPRESSION")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "zstd" => Compression::ZSTD(Default::default()),
        "uncompressed" | "none" => Compression::UNCOMPRESSED,
        _ => Compression::SNAPPY,
    }
}

/// One named, typed column for writing.
pub enum Col {
    I64(String, Vec<i64>),
    I32(String, Vec<i32>),
    U32(String, Vec<u32>),
    F64(String, Vec<f64>),
    F32(String, Vec<f32>),
    Bool(String, Vec<bool>),
    Str(String, Vec<String>),
    OptF64(String, Vec<Option<f64>>),
    OptF32(String, Vec<Option<f32>>),
    OptI32(String, Vec<Option<i32>>),
    OptStr(String, Vec<Option<String>>),
    ListF32(String, Vec<Vec<f32>>),
    ListF64(String, Vec<Vec<f64>>),
    /// Like `ListF32` but encoded as an Arrow `LargeList` (64-bit offsets).
    /// Required for columns whose total list-value count can exceed the ~2.1B
    /// limit of the 32-bit `ListArray` offset buffer (e.g. per-fragment
    /// chromatograms when extraction accepts a very large candidate set).
    LargeListF32(String, Vec<Vec<f32>>),
    /// Like `LargeListF32`, already packed into flat Arrow `LargeList` buffers:
    /// `offsets` has `nrows + 1` monotonically non-decreasing `i64` entries starting at `0`
    /// with `*offsets.last() == values.len() as i64`, and `values` holds all `f32` elements
    /// contiguously. Moves both `Vec`s directly into Arrow without a builder copy (`ZTS-08`).
    LargeListF32Flat(String, Vec<i64>, Vec<f32>),
}

impl Col {
    fn name(&self) -> &str {
        match self {
            Col::I64(n, _)
            | Col::I32(n, _)
            | Col::U32(n, _)
            | Col::F64(n, _)
            | Col::F32(n, _)
            | Col::Bool(n, _)
            | Col::Str(n, _)
            | Col::OptF64(n, _)
            | Col::OptF32(n, _)
            | Col::OptI32(n, _)
            | Col::OptStr(n, _)
            | Col::ListF32(n, _)
            | Col::ListF64(n, _)
            | Col::LargeListF32(n, _)
            | Col::LargeListF32Flat(n, _, _) => n,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Col::I64(_, v) => v.len(),
            Col::I32(_, v) => v.len(),
            Col::U32(_, v) => v.len(),
            Col::F64(_, v) => v.len(),
            Col::F32(_, v) => v.len(),
            Col::Bool(_, v) => v.len(),
            Col::Str(_, v) => v.len(),
            Col::OptF64(_, v) => v.len(),
            Col::OptF32(_, v) => v.len(),
            Col::OptI32(_, v) => v.len(),
            Col::OptStr(_, v) => v.len(),
            Col::ListF32(_, v) => v.len(),
            Col::ListF64(_, v) => v.len(),
            Col::LargeListF32(_, v) => v.len(),
            Col::LargeListF32Flat(_, offsets, _) => offsets.len().saturating_sub(1),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn field(&self) -> Field {
        let item32 = || Arc::new(Field::new("item", DataType::Float32, true));
        let item64 = || Arc::new(Field::new("item", DataType::Float64, true));
        match self {
            Col::I64(n, _) => Field::new(n, DataType::Int64, false),
            Col::I32(n, _) => Field::new(n, DataType::Int32, false),
            Col::U32(n, _) => Field::new(n, DataType::UInt32, false),
            Col::F64(n, _) => Field::new(n, DataType::Float64, false),
            Col::F32(n, _) => Field::new(n, DataType::Float32, false),
            Col::Bool(n, _) => Field::new(n, DataType::Boolean, false),
            Col::Str(n, _) => Field::new(n, DataType::Utf8, false),
            Col::OptF64(n, _) => Field::new(n, DataType::Float64, true),
            Col::OptF32(n, _) => Field::new(n, DataType::Float32, true),
            Col::OptI32(n, _) => Field::new(n, DataType::Int32, true),
            Col::OptStr(n, _) => Field::new(n, DataType::Utf8, true),
            Col::ListF32(n, _) => Field::new(n, DataType::List(item32()), true),
            Col::ListF64(n, _) => Field::new(n, DataType::List(item64()), true),
            Col::LargeListF32(n, _) | Col::LargeListF32Flat(n, _, _) => {
                Field::new(n, DataType::LargeList(item32()), true)
            }
        }
    }

    /// Consuming counterpart to a borrowing `array()`: moves the inner `Vec`
    /// into the Arrow array instead of cloning it, so `write_table` copies the
    /// column data only once. Field name/type/nullability are unchanged.
    fn into_array(self) -> ArrayRef {
        match self {
            Col::I64(_, v) => Arc::new(Int64Array::from(v)),
            Col::I32(_, v) => Arc::new(Int32Array::from(v)),
            Col::U32(_, v) => Arc::new(UInt32Array::from(v)),
            Col::F64(_, v) => Arc::new(Float64Array::from(v)),
            Col::F32(_, v) => Arc::new(Float32Array::from(v)),
            Col::Bool(_, v) => Arc::new(BooleanArray::from(v)),
            Col::Str(_, v) => Arc::new(StringArray::from(v)),
            Col::OptF64(_, v) => Arc::new(Float64Array::from(v)),
            Col::OptF32(_, v) => Arc::new(Float32Array::from(v)),
            Col::OptI32(_, v) => Arc::new(Int32Array::from(v)),
            Col::OptStr(_, v) => Arc::new(StringArray::from(v)),
            Col::ListF32(_, v) => {
                // Reserve the exact total up front and CONSUME the source rows, so each
                // inner Vec is freed as it is copied. Building without capacity reallocated
                // the values buffer repeatedly, and borrowing kept the whole source
                // Vec<Vec<f32>> alive alongside the finished array -- two full copies of
                // the chromatogram values at peak.
                let total: usize = v.iter().map(|r| r.len()).sum();
                let mut b =
                    ListBuilder::with_capacity(Float32Builder::with_capacity(total), v.len());
                for row in v {
                    b.values().append_slice(&row);
                    b.append(true);
                }
                Arc::new(b.finish())
            }
            Col::ListF64(_, v) => {
                use arrow::array::Float64Builder;
                // See ListF32: reserve exactly, and consume so inner Vecs free as copied.
                let total: usize = v.iter().map(|r| r.len()).sum();
                let mut b =
                    ListBuilder::with_capacity(Float64Builder::with_capacity(total), v.len());
                for row in v {
                    b.values().append_slice(&row);
                    b.append(true);
                }
                Arc::new(b.finish())
            }
            Col::LargeListF32(_, v) => {
                // Same as ListF32, and this is the variant that carries the very large
                // chromatogram columns (tens of millions of rows), so the reserve and the
                // progressive free matter most here. Build the flat Arrow buffers directly
                // to skip `LargeListBuilder` / `NullBufferBuilder` overhead.
                use arrow::buffer::{OffsetBuffer, ScalarBuffer};
                let total: usize = v.iter().map(|r| r.len()).sum();
                let mut offsets = Vec::with_capacity(v.len() + 1);
                offsets.push(0i64);
                let mut values = Vec::with_capacity(total);
                for row in v {
                    values.extend_from_slice(&row);
                    offsets.push(values.len() as i64);
                }
                let field = Arc::new(Field::new("item", DataType::Float32, true));
                let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
                let values: ArrayRef = Arc::new(Float32Array::from(values));
                Arc::new(LargeListArray::new(field, offsets, values, None))
            }
            Col::LargeListF32Flat(_, offsets, values) => {
                use arrow::buffer::{OffsetBuffer, ScalarBuffer};
                let field = Arc::new(Field::new("item", DataType::Float32, true));
                let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
                let values: ArrayRef = Arc::new(Float32Array::from(values));
                Arc::new(LargeListArray::new(field, offsets, values, None))
            }
        }
    }
}

/// Validate a set of typed columns: at least one column, unique names, equal lengths.
/// Returns the row count.
///
/// Split out of [`cols_to_batch`] so [`write_table`] can check the WHOLE column set once,
/// before it starts consuming the columns chunk by chunk, and still report exactly the
/// errors it always reported.
fn validate_cols(path: &str, cols: &[Col]) -> Result<usize> {
    if cols.is_empty() {
        return Err(anyhow!("write_table: no columns for {path}"));
    }
    // Reject duplicate column names: Arrow allows them but readers resolve a
    // name to the first match, silently hiding the second column.
    let mut names = std::collections::HashSet::new();
    for c in cols {
        if !names.insert(c.name()) {
            return Err(anyhow!(
                "write_table: duplicate column '{}' for {path}",
                c.name()
            ));
        }
    }
    for c in cols {
        if let Col::LargeListF32Flat(name, offsets, values) = c {
            if offsets.first() != Some(&0) {
                return Err(anyhow!(
                    "write_table: column '{name}' for {path} has invalid flat list offsets \
                     (must be non-empty and start at 0)"
                ));
            }
            if !offsets.windows(2).all(|w| w[0] <= w[1]) {
                return Err(anyhow!(
                    "write_table: column '{name}' for {path} has non-monotonic flat list offsets"
                ));
            }
            let last = *offsets.last().expect("non-empty checked above");
            if usize::try_from(last).ok() != Some(values.len()) {
                return Err(anyhow!(
                    "write_table: column '{name}' for {path} has flat list offset tail {last} \
                     but {} values",
                    values.len()
                ));
            }
        }
    }
    let nrows = cols[0].len();
    for c in cols {
        if c.len() != nrows {
            return Err(anyhow!(
                "write_table: column '{}' has {} rows, expected {}",
                c.name(),
                c.len(),
                nrows
            ));
        }
    }
    Ok(nrows)
}

/// Validate a set of typed columns and turn them into one Arrow schema + record batch.
/// Shared by [`write_table`] (one batch per chunk) and [`TableWriter`] (one batch per
/// caller chunk), so both write paths declare a column identically.
fn cols_to_batch(path: &str, cols: Vec<Col>) -> Result<(Arc<Schema>, RecordBatch)> {
    validate_cols(path, &cols)?;
    // A Utf8 array has 32-bit offsets and arrow panics past them; refuse instead.
    for c in &cols {
        let bytes: usize = match c {
            Col::Str(_, v) => v.iter().map(|s| s.len()).sum(),
            Col::OptStr(_, v) => v.iter().flatten().map(|s| s.len()).sum(),
            _ => 0,
        };
        if bytes > i32::MAX as usize {
            return Err(anyhow!(
                "write_table: column '{}' holds {bytes} bytes of text in one chunk of {path}, \
                 over the 2 GiB a utf8 chunk can hold; write it in smaller chunks",
                c.name()
            ));
        }
    }
    let fields: Vec<Field> = cols.iter().map(|c| c.field()).collect();
    let schema = Arc::new(Schema::new(fields));
    // Consume the columns so each Vec is moved into its Arrow array rather than
    // cloned. `fields` above already captured everything the schema needs.
    let arrays: Vec<ArrayRef> = cols.into_iter().map(|c| c.into_array()).collect();
    let batch = RecordBatch::try_new(schema.clone(), arrays)
        .with_context(|| format!("building record batch for {path}"))?;
    Ok((schema, batch))
}

/// The FLOAT and DOUBLE leaves of `schema` as (path, width), for the tests and benches.
#[cfg(test)]
fn float_leaf_paths(schema: &Schema) -> Vec<(ColumnPath, usize)> {
    float_leaves(schema)
        .into_iter()
        .map(|l| (l.path, l.width))
        .collect()
}

/// The dictionary page size limit for one FLOAT or DOUBLE leaf of a chunk of
/// `row_group_rows` rows, or `None` to leave parquet-rs's 1 MB default in place.
///
/// A dictionary pays off on CARDINALITY RELATIVE TO THE CHUNK, and an absolute byte limit
/// is the one thing that cannot express it. Measured
/// (`bench_float_dictionary_limit_by_cardinality`, f64, snappy, 65,536-row groups, against
/// parquet-rs's default), for a column whose per-row-group cardinality is a fraction `c`
/// of the chunk's rows, disabling the dictionary costs +380% at c = 0.01, +852% at 0.05,
/// +231% at 0.125, +108% at 0.25 and +34% at 0.5, breaks even at 0.75, and only gains
/// (-19.7%) at c = 1. So the fallback must fire near c = 1 and nowhere below it.
///
/// `0.5 * rows * leaf_bytes` is the shipped point: half the chunk's values, whatever they
/// weigh. The width matters and is not cosmetic -- a limit sized for f64 is 1.5 times a
/// whole f32 chunk, so every scalar f32 column would keep its dictionary unconditionally
/// and the rule would silently do nothing for `predicted_intensity`, `irt` and every other
/// f32 leaf. It is deliberately short of the c = 0.75 break-even, because the fallback is
/// PREFIX-based: the pages written before it fires keep their dictionary and cannot be
/// undone, so a fallback that fires only at the break-even recovers very little. Measured
/// at c = 1 (65,536-row groups): -19.7% for a disable, -15.1% at c = 0.25, -10.1% at
/// c = 0.5, -4.9% at c = 0.75, 0% at c = 1.
///
/// Uncapped chunks keep the 1 MB default. Their break-even would be 6 MB, so parquet's own
/// default is if anything too EAGER there -- a 1,048,576-row chunk falls back at c = 0.125,
/// where the sweep says the dictionary was still worth +231% -- but raising a limit is a
/// different change with a different memory profile and is not in this one. This function
/// only ever LOWERS the limit, so it cannot move a byte of a file written without a cap.
///
/// The 0.75 is a conservatism choice and the alternatives are measured. Over the 92 real
/// artifacts of `ci/smoke.sh`, rewritten at each artifact's own row-group size
/// (`bench_rewrite_a_real_artifact`), against parquet-rs's default:
///
/// | rule | total | worst single artifact |
/// |---|---|---|
/// | dictionary disabled on float leaves | -0.93% | +18.7% (`fragment_library_fragments`) |
/// | 16 KiB fixed limit on float leaves | +0.48% | +30.7% (same) |
/// | 16 KiB limit on EVERY leaf | +1.39% | +30.7% (same) |
/// | c = 0.25 | -1.09% | +17.4% (`scored_combined`) |
/// | **c = 0.5, shipped** | **-2.24%** | **none** |
/// | c = 0.75 | -2.19% | none |
///
/// c = 0.5 and c = 0.75 are the only two that regress nothing, and they tie on this set;
/// c = 0.5 is taken because it is twice as good on the shape the change exists for
/// (`bench_dictionary_rules_on_a_features_shaped_table`: -10.1% against -4.9%). Its cost
/// is a wider synthetic loss band, 0.5 < c < 0.9, peaking at +50.6%, against 0.75 < c < 0.95
/// peaking at +18.4%. No artifact measured here falls in either band, but neither set is
/// production-scale; re-derive from the two benches before moving it.
fn float_dictionary_page_size_limit(
    row_group_rows: Option<usize>,
    leaf_bytes: usize,
) -> Option<usize> {
    row_group_rows
        .map(|rows| rows.saturating_mul(leaf_bytes) / 2)
        .filter(|&limit| limit < parquet::file::properties::DEFAULT_DICTIONARY_PAGE_SIZE_LIMIT)
}

/// The most rows a capped writer puts in one data page (see [`writer_props`], "PAGES").
///
/// A column writer holds its open page's values until the page is cut, so a larger row
/// limit is a larger in-progress buffer per column. Measured through the writer's own
/// `memory_size` (`bench_rewrite_a_real_artifact`, peak over the write): the 398-column
/// competed table in one 131,072-row group went from 551.9 to 620.2 MB (+12%), the features
/// table at 65,536-row groups from 327.8 to 316.3 MB (fewer page headers outweigh the
/// buffer), the chromatograms from 24.3 to 24.9 MB. Every cap the engine sets is at most
/// this value, so the bound only stops a future, larger cap from buffering a whole
/// multi-million-row chunk per column.
const MAX_DATA_PAGE_ROWS: usize = 1 << 17;

/// Above this fraction of distinct values in the planning sample, a float leaf of a capped
/// writer is written without a dictionary at all ([`EncodingPlan`]).
///
/// The break-even of a disable against a full dictionary is c = 0.75 of the chunk's values
/// distinct, and a disable gains 19.7% at c = 1 and costs 34% at c = 0.5
/// ([`float_dictionary_page_size_limit`] has the sweep). The threshold is applied to the
/// sample, a quarter of a row group ([`PLAN_SAMPLE_FRACTION`]), so it only means the same c
/// when a leaf's repeats scale with the rows, which is what the engine's float columns look
/// like: a few values repeated often (zeros, a noise floor, a clamp) and a near-unique rest.
/// Measured on the AIF artifacts rewritten at their own row-group sizes
/// (`bench_rewrite_a_real_artifact`), 0.8 is the best of the three thresholds tried on
/// every table, against the unplanned layout:
///
/// | artifact (row group) | 0.8 | 0.9 | 0.95 |
/// |---|---|---|---|
/// | features (65,536) | -8.6% | -7.9% | -7.3% |
/// | psms_competed (131,072) | -14.9% | -13.8% | -12.6% |
/// | chromatograms (65,536) | -6.3% | -5.8% | -5.8% |
/// | spectra_ms2 (2,048) | -0.2% | +1.8% | +1.8% |
///
/// The case it can get wrong is a leaf drawn evenly from a vocabulary of about twice the
/// sample's rows: its sample is 80% distinct while the whole chunk is only about 46%, where
/// the disable costs about 40%. No measured column has that shape; a quantised feature
/// that does would show up in the bench as a leaf the plan lost on.
const PLAN_PLAIN_ABOVE_DISTINCT: f64 = 0.8;

/// A sample with fewer non-null values of a leaf than this does not disable that leaf's
/// dictionary: the distinct fraction of a handful of values says little about a row group.
const PLAN_MIN_VALUES: usize = 4_096;

/// Maximum values sampled per list leaf by [`EncodingPlan::with_threshold`] (ZTS-02).
///
/// A dense list leaf (MS1 peak lists, wide chromatograms) can hold tens of millions of
/// values inside `plan_sample_rows` rows. Capping the distinctness sample to 65,536 evenly
/// spaced values across the full sample keeps planning memory to ~2 MB per leaf while
/// preserving exact `LeafPlan::values` (and therefore `values_per_row()` and the
/// dictionary limit) and chunk-independence.
const PLAN_LIST_MAX_VALUES: usize = 65_536;

/// A capped writer plans its float encodings from the first `cap / PLAN_SAMPLE_FRACTION`
/// rows it is given, whatever the chunks they arrive in.
const PLAN_SAMPLE_FRACTION: usize = 4;

/// The rows a writer capped at `row_group_rows` samples before it plans.
fn plan_sample_rows(row_group_rows: usize) -> usize {
    row_group_rows.div_ceil(PLAN_SAMPLE_FRACTION).max(1)
}

/// One FLOAT or DOUBLE parquet leaf of an Arrow schema: its path as the writer spells it,
/// its value width, and the Arrow root column it lives under.
struct FloatLeaf {
    path: ColumnPath,
    width: usize,
    root: usize,
}

/// The parquet leaves of `schema` whose physical type is FLOAT or DOUBLE, as the writer
/// will name them, with their Arrow root columns. Derived with the same converter the
/// [`ArrowWriter`](parquet::arrow::ArrowWriter) uses, so a list column's leaf path (`trace.list.item`) is the writer's own
/// spelling rather than a guess. A schema the converter rejects yields no leaves; the writer
/// reports that failure itself.
fn float_leaves(schema: &Schema) -> Vec<FloatLeaf> {
    let Ok(desc) = ArrowSchemaConverter::new()
        .with_coerce_types(false)
        .convert(schema)
    else {
        return Vec::new();
    };
    (0..desc.num_columns())
        .filter_map(|i| {
            let c = desc.column(i);
            let width = match c.physical_type() {
                PhysicalType::FLOAT => 4,
                PhysicalType::DOUBLE => 8,
                _ => return None,
            };
            Some(FloatLeaf {
                path: c.path().clone(),
                width,
                root: desc.get_column_root_idx(i),
            })
        })
        .collect()
}

/// What a capped writer learned about one float leaf from its first rows.
#[derive(Clone, Debug, PartialEq)]
struct LeafPlan {
    path: ColumnPath,
    /// Rows of the sample.
    rows: usize,
    /// Non-null values of the leaf in the sample: at most one per row for a scalar, the
    /// summed list lengths for a list leaf.
    values: usize,
    /// At least [`PLAN_MIN_VALUES`] values, of which more than [`PLAN_PLAIN_ABOVE_DISTINCT`]
    /// are distinct.
    near_unique: bool,
}

impl LeafPlan {
    /// Values of the leaf per row, rounded up and at least one.
    fn values_per_row(&self) -> usize {
        self.values.div_ceil(self.rows.max(1)).max(1)
    }
}

/// The float encodings of a capped writer, planned from the first rows it is given
/// (docs/03_io_layer.md, "Float encodings planned from the first rows").
///
/// [`writer_props`] decides each float leaf's dictionary before a single value is seen, so
/// it sizes a dictionary LIMIT from the row-group cap and lets parquet fall back to PLAIN
/// when the limit fills. The fallback is prefix-based: the pages written before it fires
/// keep their dictionary, so a near-unique column still pays for a dictionary page and for
/// the index pages that address it. And the limit counts ROWS, which is wrong for a list
/// leaf, whose chunk holds a list's worth of values per row: the chromatogram `rt` and
/// `intensity` leaves (about 50 values a row) had their dictionary cut at 128 KB of a 13 MB
/// chunk, where the dictionary was worth keeping.
///
/// The plan looks at the first [`plan_sample_rows`] rows before the first byte is encoded:
///
/// * a leaf whose sampled values are near-unique ([`PLAN_PLAIN_ABOVE_DISTINCT`]) is written
///   PLAIN from its first page, with no dictionary to pay for;
/// * every other float leaf keeps the dictionary limit of [`writer_props`], sized from the
///   leaf's VALUES per row group (the sampled values per row times the cap) instead of its
///   rows, so a list leaf keeps parquet's 1 MB default and a scalar leaf is as before.
///
/// The sample is taken by rows, not by chunks: the same rows written in any chunking plan
/// the same encodings. Distinct values are counted by bit pattern, which is how parquet's
/// dictionary interns floats, and a distinct COUNT does not depend on hash iteration order,
/// so a plan is a deterministic function of the first rows.
#[derive(Clone, Debug, Default, PartialEq)]
struct EncodingPlan {
    leaves: Vec<LeafPlan>,
}

impl EncodingPlan {
    /// Plan the float leaves of `schema` from the first `sample_rows` rows of `batches`.
    fn of(schema: &Schema, batches: &[RecordBatch], sample_rows: usize) -> EncodingPlan {
        Self::with_threshold(schema, batches, sample_rows, PLAN_PLAIN_ABOVE_DISTINCT)
    }

    /// [`EncodingPlan::of`] at another distinct-fraction threshold (the benches sweep it).
    fn with_threshold(
        schema: &Schema,
        batches: &[RecordBatch],
        sample_rows: usize,
        threshold: f64,
    ) -> EncodingPlan {
        let mut sample: Vec<RecordBatch> = Vec::new();
        let mut rows = 0usize;
        for b in batches {
            if rows >= sample_rows {
                break;
            }
            let take = b.num_rows().min(sample_rows - rows);
            if take > 0 {
                sample.push(b.slice(0, take));
                rows += take;
            }
        }
        use rayon::prelude::*;
        let leaves_in = float_leaves(schema);
        // One leaf's count is independent of the others', and `collect` keeps leaf order.
        // Route through the bounded codec pool rather than hijacking the global rayon pool.
        let pool = codec_pool();
        let leaves = match crate::codec::claim(&pool) {
            Some(turn) => turn.run(move || {
                leaves_in
                    .into_par_iter()
                    .filter_map(|leaf| {
                        let (values, bits) = sample_float_bits(&sample, leaf.root)?;
                        Some(LeafPlan {
                            path: leaf.path,
                            rows,
                            values,
                            near_unique: near_unique(&bits, threshold),
                        })
                    })
                    .collect()
            }),
            None => leaves_in
                .into_iter()
                .filter_map(|leaf| {
                    let (values, bits) = sample_float_bits(&sample, leaf.root)?;
                    Some(LeafPlan {
                        path: leaf.path,
                        rows,
                        values,
                        near_unique: near_unique(&bits, threshold),
                    })
                })
                .collect(),
        };
        EncodingPlan { leaves }
    }

    fn leaf(&self, path: &ColumnPath) -> Option<&LeafPlan> {
        self.leaves.iter().find(|l| &l.path == path)
    }
}

/// Append the bit patterns of all non-null values of a flat Float32 or Float64 array to
/// `out`. `None` for any other type.
fn push_flat_bits(values: &ArrayRef, out: &mut Vec<u64>) -> Option<()> {
    match values.data_type() {
        DataType::Float64 => {
            let a = values.as_any().downcast_ref::<Float64Array>()?;
            out.extend(a.iter().flatten().map(f64::to_bits));
        }
        DataType::Float32 => {
            let a = values.as_any().downcast_ref::<Float32Array>()?;
            out.extend(a.iter().flatten().map(|v| u64::from(v.to_bits())));
        }
        _ => return None,
    }
    Some(())
}

/// The child values slice spanned by a `List` or `LargeList` column.
fn list_child_slice(col: &ArrayRef) -> Option<ArrayRef> {
    match col.data_type() {
        DataType::List(_) => {
            let l = col.as_any().downcast_ref::<ListArray>()?;
            let offsets = l.value_offsets();
            let lo = usize::try_from(*offsets.first()?).ok()?;
            let hi = usize::try_from(*offsets.last()?).ok()?;
            Some(l.values().slice(lo, hi.checked_sub(lo)?))
        }
        DataType::LargeList(_) => {
            let l = col.as_any().downcast_ref::<LargeListArray>()?;
            let offsets = l.value_offsets();
            let lo = usize::try_from(*offsets.first()?).ok()?;
            let hi = usize::try_from(*offsets.last()?).ok()?;
            Some(l.values().slice(lo, hi.checked_sub(lo)?))
        }
        _ => None,
    }
}

/// Collect `(total_non_null_values, sampled_bit_patterns)` for float root column `root`
/// across `sample`. Scalar columns sample every non-null value; list columns (`List` /
/// `LargeList`) count every non-null value for `LeafPlan::values_per_row` while capping the
/// distinctness sample to at most [`PLAN_LIST_MAX_VALUES`] evenly spaced slots across the
/// full sample (chunk-invariant). `None` for any other shape, whose leaf keeps the
/// unplanned rule.
fn sample_float_bits(sample: &[RecordBatch], root: usize) -> Option<(usize, Vec<u64>)> {
    let Some(first) = sample.first() else {
        return Some((0, Vec::new()));
    };
    match first.column(root).data_type() {
        DataType::Float64 | DataType::Float32 => {
            let mut bits = Vec::new();
            for b in sample {
                push_flat_bits(b.column(root), &mut bits)?;
            }
            Some((bits.len(), bits))
        }
        DataType::List(_) | DataType::LargeList(_) => {
            let mut slices: Vec<ArrayRef> = Vec::with_capacity(sample.len());
            let mut total_slots = 0usize;
            let mut total_non_null = 0usize;
            for b in sample {
                let child = list_child_slice(b.column(root))?;
                if !matches!(child.data_type(), DataType::Float32 | DataType::Float64) {
                    return None;
                }
                total_slots += child.len();
                total_non_null += child.len() - child.null_count();
                slices.push(child);
            }
            if total_slots <= PLAN_LIST_MAX_VALUES {
                let mut bits = Vec::with_capacity(total_non_null);
                for child in &slices {
                    push_flat_bits(child, &mut bits)?;
                }
                return Some((total_non_null, bits));
            }
            // Evenly spaced rational stride `g = (m * total_slots) / PLAN_LIST_MAX_VALUES`
            // over the concatenated list-child stream: strictly ascending, visits every
            // region of the sample regardless of batch boundaries, and avoids period-aliasing
            // with integer strides.
            let mut bits = Vec::with_capacity(PLAN_LIST_MAX_VALUES);
            let mut base = 0usize;
            let mut m = 0usize;
            for child in &slices {
                if m >= PLAN_LIST_MAX_VALUES {
                    break;
                }
                let end = base + child.len();
                match child.data_type() {
                    DataType::Float64 => {
                        let a = child.as_any().downcast_ref::<Float64Array>()?;
                        let vals: &[f64] = a.values();
                        let has_nulls = a.null_count() > 0;
                        while m < PLAN_LIST_MAX_VALUES {
                            let g = ((m as u128 * total_slots as u128)
                                / PLAN_LIST_MAX_VALUES as u128)
                                as usize;
                            if g >= end {
                                break;
                            }
                            let local = g - base;
                            if !has_nulls || a.is_valid(local) {
                                bits.push(vals[local].to_bits());
                            }
                            m += 1;
                        }
                    }
                    DataType::Float32 => {
                        let a = child.as_any().downcast_ref::<Float32Array>()?;
                        let vals: &[f32] = a.values();
                        let has_nulls = a.null_count() > 0;
                        while m < PLAN_LIST_MAX_VALUES {
                            let g = ((m as u128 * total_slots as u128)
                                / PLAN_LIST_MAX_VALUES as u128)
                                as usize;
                            if g >= end {
                                break;
                            }
                            let local = g - base;
                            if !has_nulls || a.is_valid(local) {
                                bits.push(u64::from(vals[local].to_bits()));
                            }
                            m += 1;
                        }
                    }
                    _ => return None,
                }
                base = end;
            }
            Some((total_non_null, bits))
        }
        _ => None,
    }
}

/// Whether `bits` holds at least [`PLAN_MIN_VALUES`] values of which more than `threshold`
/// ([`PLAN_PLAIN_ABOVE_DISTINCT`] in the writers) are distinct. The count stops as soon as
/// too many repeats have been seen to pass, so a low-cardinality leaf costs a fraction of a
/// pass.
fn near_unique(bits: &[u64], threshold: f64) -> bool {
    if bits.len() < PLAN_MIN_VALUES {
        return false;
    }
    let allowed_repeats = ((1.0 - threshold) * bits.len() as f64) as usize;
    let mut seen = std::collections::HashSet::with_capacity(bits.len());
    let mut repeats = 0usize;
    for &b in bits {
        if !seen.insert(b) {
            repeats += 1;
            if repeats > allowed_repeats {
                return false;
            }
        }
    }
    true
}

/// Writer properties for one artifact: the codec, an optional row-group cap, and a
/// row-group-sized dictionary page size limit on the f32/f64 leaves.
///
/// parquet-rs enables dictionary encoding for every column and keeps it until the
/// dictionary reaches `dictionary_page_size_limit`, 1 MB by default, i.e. 131,072 distinct
/// f64 or 262,144 distinct f32; past that the column chunk writes the rest of its pages
/// PLAIN. A near-unique float column is the case the dictionary can never pay for -- the
/// dictionary page holds essentially every value and the bit-packed index is pure overhead
/// on top -- and at every row-group cap this engine uses (`FEATURE_ROW_GROUP_ROWS` 65,536,
/// `COMPETED_ROW_GROUP_ROWS`, `HANDOFF_ROW_GROUP_ROWS` and the library/pool `ROW_GROUP_ROWS`
/// 131,072) the chunk ends before the 1 MB limit can be reached, so the fallback never
/// fires and the whole chunk is written RLE_DICTIONARY. The chromatogram list leaves are
/// NOT the exception one might expect: `rt.list.item` and `intensity.list.item` on a
/// shipped chromatograms.parquet both report RLE_DICTIONARY and a dictionary page offset,
/// and they are the largest column chunks in the pipeline.
///
/// [`float_dictionary_page_size_limit`] lowers that limit, per float leaf, to HALF of
/// what the leaf's own values would weigh in the chunk; it has the whole argument and
/// the numbers. Three things follow that are easy to get wrong:
///
/// * It is a LIMIT, not a disable. Disabling the dictionary on float leaves keys on
///   physical type, but the discriminator is cardinality, and the engine writes both kinds
///   in the same table: CLAUDE.md records 10-11 constant columns among the 387 Extended
///   features, plus indicator and small-count features carried as f64. A constant f64
///   column costs +8,130% without its dictionary, a binary one +3,363%, a 0..20 count
///   +855% and a 1,001-valued quantised f32 +9%
///   (`bench_dictionary_rules_by_column_shape`, 1,000,000 rows, 131,072-row groups). Under
///   this rule all four are byte-for-byte what the dictionary produced.
/// * It applies to float leaves ONLY. The same limit set globally would also recover the
///   id columns (unique i32 6.050 -> 4.054 MB, -33%; run-length i32 2.074 -> 1.236 MB,
///   -40%) and costs nothing on two- and three-valued columns, which makes it tempting. It
///   is refused on a shape those probes do not contain: a 20,000-accession `protein` column
///   over 1,000,000 rows goes 3.337 -> 9.091 MB, +172% capped and +340% uncapped, because
///   20,000 accessions need about 320 KB of dictionary. Over the real smoke artifacts it is
///   the worst of every rule tried, +1.39%. A per-column INTEGER rule could still take the
///   id-column gain; it is unmeasured on the real library tables and is not in this change.
/// * It applies to CAPPED writers only, and three writers here are not capped.
///   `write_table`, `write_batches` and `BatchWriter::new` pass no cap and inherit
///   parquet-rs's `DEFAULT_MAX_ROW_GROUP_ROW_COUNT` of 1,048,576; `stages/rescore.rs`
///   writes psms_scored.parquet through `BatchWriter::new`, so it is one of them. Those
///   files are byte-identical to what the previous binary wrote.
///
/// WHAT THIS IS WORTH, and it is deliberately less than a disable would be. Over the 92
/// real artifacts of `ci/smoke.sh`, each rewritten at its own row-group size, this rule is
/// -2.24% with no artifact regressed, against -0.93% and a +18.7% worst artifact for
/// disabling the dictionary outright; on a features-shaped table it is -10.1% against the
/// disable's -18.5%. So it takes a bit over half the gain and none of the risk.
///
/// The ceiling is structural, not a tuning failure. parquet's fallback is PREFIX-based:
/// the pages written before it fires keep their dictionary, so a rule that waits to see
/// the data can never recover what a rule that decided in advance would have. The -13.2%
/// a disable measured on a shipped `features.parquet` and -20.9% on a
/// `chromatograms.parquet` are real, and they are the price of being wrong by two orders
/// of magnitude on any float column that turns out to be low-cardinality. Expect roughly
/// half of those numbers here.
///
/// The read side is not claimed in either direction and neither is the write: repeats of
/// the IDENTICAL arm spread 10-20% on this host, which is wider than any difference
/// measured between arms.
///
/// EQUALITY. Every artifact written through a CAPPED writer whose schema has a float leaf
/// gets different bytes and a different blake3 content hash, exactly as the
/// `MUMDIA_PARQUET_COMPRESSION` knob already does. The decoded f32/f64 values are
/// identical, the dictionary rule leaves every non-float column chunk as it would be
/// without it, and files from the uncapped writers do not move at all
/// (`the_float_limit_shrinks_high_cardinality_leaves_and_touches_nothing_else`); the page
/// rule below changes the page boundaries of every column of a capped writer.
/// [`SpliceWriter`] copies column chunks without re-encoding, so a pooled table assembled
/// from a mix of pre- and post-change band artifacts carries both encodings in different
/// row groups. That is legal parquet and reads correctly, but such a file is reproducible
/// from neither binary alone; re-run the bands rather than pooling across the upgrade.
///
/// PAGES. A capped writer also cuts its data pages by size only (a data page row limit at
/// the row-group cap, [`MAX_DATA_PAGE_ROWS`] at most), not every 20,000 rows as parquet-rs
/// does by default. parquet-rs's synchronous reader fetches every page with its own seek, so
/// a scalar column of a 65,536-row group was four page reads and is now one; on a spinning
/// array, where a reader of a 398-column table is seek-bound (docs/03_io_layer.md,
/// "Sequential row-group reads"), the page count is the read cost. Pages still end at
/// parquet's 1 MB data page size, so list leaves, whose pages were already cut by size,
/// barely change. Measured on the AIF artifacts rewritten at their own row-group sizes
/// (`bench_rewrite_a_real_artifact`, against the c = 0.5 rule with 20,000-row pages):
/// features.parquet (65,536-row groups) 2,003 -> 1,039 data pages at +0.5% bytes,
/// psms_competed.parquet (131,072) 1,592 -> 399 at +0.5%, chromatograms.parquet (65,536)
/// 1,141 -> 947 at +0.05%. Read and write times from the page cache did not move beyond the
/// run-to-run noise. The values are unchanged, and the uncapped writers' files do not move.
///
/// PLAN. Every float leaf that `plan` covers is decided by the plan instead: written PLAIN
/// when its sample was near-unique, otherwise given the dictionary limit sized from its
/// values per row group rather than its rows ([`EncodingPlan`]). A leaf the plan does not
/// cover keeps the unplanned rule above, and so does every leaf when `plan` is `None`.
/// Every leaf under a root column named in `plain` is written without a dictionary whatever
/// the plan says ([`WriteOptions::plain_column`]).
fn writer_props(
    schema: &Schema,
    row_group_rows: Option<usize>,
    plan: Option<&EncodingPlan>,
    plain: &[String],
) -> WriterProperties {
    let mut b = WriterProperties::builder().set_compression(codec());
    if let Some(n) = row_group_rows {
        b = b
            .set_max_row_group_row_count(Some(n.max(1)))
            .set_data_page_row_count_limit(data_page_rows(n));
    }
    let plain_leaves = plain_leaf_paths(schema, plain);
    for leaf in &plain_leaves {
        b = b.set_column_dictionary_enabled(leaf.clone(), false);
    }
    for leaf in float_leaves(schema) {
        if plain_leaves.contains(&leaf.path) {
            continue;
        }
        let planned = plan.and_then(|p| p.leaf(&leaf.path));
        if planned.is_some_and(|l| l.near_unique) {
            b = b.set_column_dictionary_enabled(leaf.path, false);
            continue;
        }
        let chunk_values = match planned {
            Some(l) => row_group_rows.map(|r| r.saturating_mul(l.values_per_row())),
            None => row_group_rows,
        };
        if let Some(limit) = float_dictionary_page_size_limit(chunk_values, leaf.width) {
            b = b.set_column_dictionary_page_size_limit(leaf.path, limit);
        }
    }
    b.build()
}

/// The parquet leaves under the root columns of `schema` named in `plain`.
fn plain_leaf_paths(schema: &Schema, plain: &[String]) -> Vec<ColumnPath> {
    if plain.is_empty() {
        return Vec::new();
    }
    let Ok(desc) = ArrowSchemaConverter::new()
        .with_coerce_types(false)
        .convert(schema)
    else {
        return Vec::new();
    };
    (0..desc.num_columns())
        .filter(|&i| {
            let root = desc.get_column_root_idx(i);
            plain.iter().any(|p| p == schema.field(root).name())
        })
        .map(|i| desc.column(i).path().clone())
        .collect()
}

/// The data page row limit of a writer capped at `row_group_rows` rows per row group.
fn data_page_rows(row_group_rows: usize) -> usize {
    row_group_rows.clamp(1, MAX_DATA_PAGE_ROWS)
}

/// Write buffer in front of the output file (and optional hasher) (IO-04). parquet hands
/// its sink page headers and Thrift framing in small writes of a few dozen bytes between
/// page bodies; always buffering 1 MiB coalesces those OS write syscalls for both hashed
/// and unhashed artifacts and feeds blake3 large contiguous chunks when hashing is on.
const SINK_BUFFER_BYTES: usize = 1 << 20;

/// The file an artifact is written to, optionally hashed on the way (docs/03_io_layer.md,
/// "Hash on write").
///
/// Every stage used to publish its output and then read the whole file back through
/// [`crate::hash::blake3_file`] for the content hash in its report, so each artifact byte
/// crossed the disk or the page cache twice. parquet's writers only ever append to their
/// sink, so the digest of the stream is the digest of the file, and a writer opened with
/// [`WriteOptions::content_hash`] returns it from its `close_hashed` without a read-back.
struct Sink(std::io::BufWriter<crate::hash::HashingWrite<std::fs::File>>);

impl Sink {
    fn create(path: &std::path::Path, hash: bool) -> Result<Sink> {
        let file =
            std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
        Ok(Sink(std::io::BufWriter::with_capacity(
            SINK_BUFFER_BYTES,
            crate::hash::HashingWrite::new(file, hash),
        )))
    }

    /// Flush every byte to the file, close it, and return the digest of what was written
    /// when one was asked for. Called after parquet has written the footer.
    fn finish(self) -> Result<Option<String>> {
        let inner = self
            .0
            .into_inner()
            .map_err(|e| anyhow!("flushing an artifact to disk: {}", e.error()))?;
        let (file, digest) = inner.finish();
        drop(file);
        Ok(digest)
    }
}

impl std::io::Write for Sink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.write(buf)
    }

    fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        self.0.write_all(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.0.flush()
    }
}

/// The parquet encoder behind [`TableWriter`], [`BatchWriter`] and [`write_batches`].
///
/// An uncapped writer, or one whose schema has no float leaf, encodes from the first batch
/// with [`writer_props`]. A capped writer first holds its first [`plan_sample_rows`] rows,
/// plans its float encodings from them ([`EncodingPlan`]), and then encodes the held batches
/// in the order and the chunks they arrived in, so every column writer sees the sequence of
/// writes it would have seen without the plan. The columns of a row group are encoded on the
/// codec pool ([`crate::codec`]), which writes the serial arrow writer's bytes.
struct Encoder {
    state: EncoderState,
}

enum EncoderState {
    /// Holding the first rows of a capped writer until there are enough to plan from.
    Sampling {
        sink: Box<Sink>,
        schema: Arc<Schema>,
        row_group_rows: usize,
        pending: Vec<RecordBatch>,
        rows: usize,
        /// [`WriteOptions::plain_column`].
        plain: Vec<String>,
        /// [`WriteOptions::metadata`].
        metadata: Vec<(String, String)>,
        /// [`WriteOptions::row_groups_in_flight`].
        in_flight: usize,
    },
    Writing(Box<ColumnEncoder<Sink>>),
    /// Only while a transition is in flight, or after one failed.
    Poisoned,
}

impl Encoder {
    fn new(sink: Sink, schema: Arc<Schema>, opts: &WriteOptions) -> Result<Encoder> {
        if let Some(missing) = opts.plain.iter().find(|p| schema.index_of(p).is_err()) {
            return Err(anyhow!(
                "WriteOptions::plain_column({missing:?}): no such column in {:?}",
                schema
                    .fields()
                    .iter()
                    .map(|f| f.name().as_str())
                    .collect::<Vec<_>>()
            ));
        }
        let plain = opts.plain.clone();
        let metadata = opts.metadata.clone();
        let in_flight = opts.row_groups_in_flight;
        let row_group_rows = opts.row_group_rows;
        let state = match row_group_rows {
            Some(cap) if !float_leaves(&schema).is_empty() => EncoderState::Sampling {
                sink: Box::new(sink),
                schema,
                row_group_rows: cap.max(1),
                pending: Vec::new(),
                rows: 0,
                plain,
                metadata,
                in_flight,
            },
            _ => {
                let props = with_metadata(
                    writer_props(&schema, row_group_rows, None, &plain),
                    &metadata,
                );
                EncoderState::Writing(Box::new(
                    ColumnEncoder::try_new(sink, schema, props, codec_pool())?
                        .with_row_groups_in_flight(in_flight),
                ))
            }
        };
        Ok(Encoder { state })
    }

    fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        match &mut self.state {
            EncoderState::Writing(w) => Ok(w.write(batch)?),
            EncoderState::Sampling {
                pending,
                rows,
                row_group_rows,
                ..
            } => {
                // An empty batch writes nothing, as the arrow writer skips it too.
                if batch.num_rows() > 0 {
                    pending.push(batch.clone());
                    *rows += batch.num_rows();
                }
                if *rows >= plan_sample_rows(*row_group_rows) {
                    self.start()?;
                }
                Ok(())
            }
            EncoderState::Poisoned => Err(anyhow!("parquet writer used after a failed write")),
        }
    }

    /// Plan from the held rows, open the arrow writer and encode them. A no-op once writing.
    fn start(&mut self) -> Result<()> {
        if !matches!(self.state, EncoderState::Sampling { .. }) {
            return Ok(());
        }
        let EncoderState::Sampling {
            sink,
            schema,
            row_group_rows,
            pending,
            plain,
            metadata,
            in_flight,
            ..
        } = std::mem::replace(&mut self.state, EncoderState::Poisoned)
        else {
            unreachable!("checked above");
        };
        let plan = EncodingPlan::of(&schema, &pending, plan_sample_rows(row_group_rows));
        let props = with_metadata(
            writer_props(&schema, Some(row_group_rows), Some(&plan), &plain),
            &metadata,
        );
        let mut w = ColumnEncoder::try_new(*sink, schema, props, codec_pool())?
            .with_row_groups_in_flight(in_flight);
        for b in &pending {
            w.write(b)?;
        }
        self.state = EncoderState::Writing(Box::new(w));
        Ok(())
    }

    /// Encode whatever is still held, write the footer and return the sink.
    fn finish(mut self) -> Result<Sink> {
        self.start()?;
        match self.state {
            EncoderState::Writing(w) => w.into_inner(),
            _ => Err(anyhow!("parquet writer used after a failed write")),
        }
    }
}

/// How a writer lays out and accounts for the file it writes. The default is what every
/// writer here did before the options existed: parquet-rs's row-group maximum, no digest.
#[derive(Clone, Debug, Default)]
pub struct WriteOptions {
    row_group_rows: Option<usize>,
    content_hash: bool,
    /// [`WriteOptions::row_groups_in_flight`]; 0 and 1 both mean off.
    row_groups_in_flight: usize,
    plain: Vec<String>,
    metadata: Vec<(String, String)>,
}

/// `props` with `metadata` added to the footer's key-value metadata, where the arrow writer
/// then adds its own `ARROW:schema` entry. Unchanged when there is none to add, so a writer
/// that sets none writes the bytes it always wrote.
fn with_metadata(props: WriterProperties, metadata: &[(String, String)]) -> WriterProperties {
    if metadata.is_empty() {
        return props;
    }
    let kv = metadata
        .iter()
        .map(|(k, v)| parquet::file::metadata::KeyValue::new(k.clone(), v.clone()))
        .collect();
    props
        .into_builder()
        .set_key_value_metadata(Some(kv))
        .build()
}

impl WriteOptions {
    pub fn new() -> WriteOptions {
        WriteOptions::default()
    }

    /// Cap the rows per row group (see [`TableWriter::with_row_group_rows`]).
    pub fn row_group_rows(mut self, rows: usize) -> WriteOptions {
        self.row_group_rows = Some(rows.max(1));
        self
    }

    /// Encode up to `n` full row groups at once, each as one job on the codec pool, and
    /// append them in order. The file is the same bytes
    /// (`codec::ColumnEncoder::with_row_groups_in_flight`). Bounded by the codec pool: at
    /// most its threads, and off without one (`--threads 1`, `MUMDIA_PARQUET_THREADS` 0 or
    /// 1). Needs [`WriteOptions::row_group_rows`]. For a writer whose row-group encode is the
    /// bottleneck and whose few columns leave the codec pool idle: extract's 4D
    /// chromatograms.
    pub fn row_groups_in_flight(mut self, n: usize) -> WriteOptions {
        self.row_groups_in_flight = n;
        self
    }

    /// Hash the file as it is written, so the writer's `close_hashed` returns the same
    /// blake3 digest [`crate::hash::blake3_file`] would compute from the published file,
    /// without reading it back. Leave it off for files nobody records: a temporary splice
    /// source, a sidecar handoff.
    pub fn content_hash(mut self) -> WriteOptions {
        self.content_hash = true;
        self
    }

    /// Write every leaf of the root column `name` without a dictionary, whatever its type
    /// and whatever the float plan says. For a column whose repeats snappy shortens better
    /// in PLAIN form than a dictionary's bit-packed indices allow: the chromatogram `rt`
    /// axis repeats one list per fragment row of a candidate, and PLAIN made the AIF
    /// chromatograms 12.0% smaller than the planned dictionary did (docs/03_io_layer.md,
    /// "Float encodings planned from the first rows"). A name that is not a column of the
    /// written schema is an error when the writer opens.
    pub fn plain_column(mut self, name: &str) -> WriteOptions {
        if !self.plain.iter().any(|p| p == name) {
            self.plain.push(name.to_string());
        }
        self
    }

    /// Record `value` under `key` in the file's footer key-value metadata, where
    /// [`TableFile::metadata_value`] reads it back without touching a data page: for a
    /// small fact about the whole table that is not a column of it. Setting a key twice
    /// keeps the last value.
    pub fn metadata(mut self, key: &str, value: &str) -> WriteOptions {
        self.metadata.retain(|(k, _)| k != key);
        self.metadata.push((key.to_string(), value.to_string()));
        self
    }
}

/// The digest a hashed writer returns, or an error naming the writer that was never asked
/// to compute one.
fn require_digest(rows: u64, digest: Option<String>, what: &str) -> Result<Written> {
    match digest {
        Some(content_hash) => Ok(Written { rows, content_hash }),
        None => Err(anyhow!(
            "{what}: close_hashed on a writer opened without WriteOptions::content_hash"
        )),
    }
}

/// A parquet file assembled from the row groups of other parquet files, copied as bytes.
///
/// Pooling a grouped run's band artifacts is a concatenation: the rows are already in the
/// order the pooled table wants, already encoded and already compressed. Decoding and
/// re-encoding them is what the pool used to do, and on the chromatogram tables it ran at
/// 3.5 MB/s on one core against a disk that does 221 MB/s -- five hours for one run's 68 GB
/// (measured on the production seven-file experiment). Splicing the column chunks byte for
/// byte costs a copy, so the pool becomes disk-bound.
///
/// The output carries the template's parquet schema and its Arrow metadata, so a spliced
/// table reads back as the same types as the tables it came from -- including the
/// `LargeList` columns, whose distinction from `List` lives only in that metadata. Every
/// source must have that same schema; splicing is a byte copy and cannot convert anything.
///
/// The values and the row order are exactly those of the sources. The row-group boundaries
/// are the sources' own, so a spliced file is not byte-identical to a re-encoded one.
pub struct SpliceWriter {
    writer: Option<SerializedFileWriter<Sink>>,
    /// The Arrow schema the sources must share, for the caller's own checks.
    pub schema: Arc<Schema>,
    rows: u64,
    target: Option<AtomicPath>,
}

/// Where the parquet schema `src` first departs from `into`, for the splice refusal: the
/// first leaf column whose name, physical type, annotation or nullability differs, or the
/// column counts.
fn schema_difference(src: &SchemaDescriptor, into: &SchemaDescriptor) -> String {
    for (s, t) in src.columns().iter().zip(into.columns()) {
        if s.path() != t.path() {
            return format!("column {} where the table has {}", s.path(), t.path());
        }
        if s.physical_type() != t.physical_type() {
            return format!(
                "column {} is {:?} here and {:?} in the table",
                s.path(),
                s.physical_type(),
                t.physical_type()
            );
        }
        if s.self_type() != t.self_type() {
            return format!(
                "column {} differs in its type annotation or nullability",
                s.path()
            );
        }
    }
    if src.num_columns() != into.num_columns() {
        return format!(
            "{} columns against the table's {}",
            src.num_columns(),
            into.num_columns()
        );
    }
    "the column structure differs".to_string()
}

/// The parsed footer of a file to splice from, with its page index when it has one.
fn splice_meta(path: &str) -> Result<(std::fs::File, ParquetMetaData)> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {path}"))?;
    let meta = ParquetMetaDataReader::new()
        .with_page_index_policy(PageIndexPolicy::Optional)
        .parse_and_finish(&file)
        .with_context(|| format!("reading the parquet footer of {path}"))?;
    Ok((file, meta))
}

impl SpliceWriter {
    /// Create `out`, taking the schema and the Arrow metadata from `template`, which is
    /// normally the first file whose row groups will be spliced in.
    pub fn create(out: &str, template: &str) -> Result<SpliceWriter> {
        Self::open(out, template, false)
    }

    /// [`SpliceWriter::create`], hashing the spliced file as it is written so
    /// [`SpliceWriter::close_hashed`] returns its content hash without reading it back.
    pub fn create_hashed(out: &str, template: &str) -> Result<SpliceWriter> {
        Self::open(out, template, true)
    }

    fn open(out: &str, template: &str, hash: bool) -> Result<SpliceWriter> {
        let (_, meta) = splice_meta(template)?;
        let fm = meta.file_metadata();
        let props = WriterProperties::builder()
            .set_key_value_metadata(fm.key_value_metadata().cloned())
            .build();
        let schema =
            parquet::arrow::parquet_to_arrow_schema(fm.schema_descr(), fm.key_value_metadata())
                .with_context(|| format!("reading the arrow schema of {template}"))?;
        let target = AtomicPath::new(out)?;
        let file = Sink::create(target.tmp(), hash)?;
        let writer =
            SerializedFileWriter::new(file, fm.schema_descr().root_schema_ptr(), Arc::new(props))
                .with_context(|| format!("opening {out} for splicing"))?;
        Ok(SpliceWriter {
            writer: Some(writer),
            schema: Arc::new(schema),
            rows: 0,
            target: Some(target),
        })
    }

    /// Splice row groups of `src`: those whose index `keep` accepts, or all of them when
    /// `keep` accepts everything. Returns the rows appended.
    pub fn append_row_groups(&mut self, src: &str, keep: impl Fn(usize) -> bool) -> Result<u64> {
        let (file, meta) = splice_meta(src)?;
        let w = self.writer.as_mut().expect("writer closed");
        if meta.file_metadata().schema_descr() != w.schema_descr() {
            let diff = schema_difference(meta.file_metadata().schema_descr(), w.schema_descr());
            return Err(anyhow!(
                "{src} has a different parquet schema from the table being spliced into \
                 ({diff}); the tables must come from the same configuration and the same \
                 engine version (features v1 and psms_competed v3 store every feature \
                 column as f64, features v2 and psms_competed v4 store most as f32, and \
                 chromatograms v2 carries two columns v1 has not, per \
                 `extract.chromatogram_schema`), so re-run the bands with one binary and \
                 one configuration"
            ));
        }
        let mut rows = 0u64;
        for (i, rg) in meta.row_groups().iter().enumerate() {
            if !keep(i) {
                continue;
            }
            let rg_index = meta.page_index_for_row_group(i);
            let mut out = w.next_row_group()?;
            for (j, col) in rg.columns().iter().enumerate() {
                out.append_column(
                    &file,
                    ColumnCloseResult {
                        bytes_written: col.compressed_size() as u64,
                        rows_written: rg.num_rows() as u64,
                        metadata: col.clone(),
                        // The engine writes no bloom filters; the page index is carried
                        // through when the source has one.
                        bloom_filter: None,
                        column_index: rg_index.column_index(j).cloned(),
                        offset_index: rg_index.offset_index(j).cloned(),
                    },
                )?;
            }
            out.close()?;
            rows += rg.num_rows() as u64;
        }
        self.rows += rows;
        Ok(rows)
    }

    /// The row groups of `src`, as (first row, row count) in file order.
    pub fn row_group_spans(src: &str) -> Result<Vec<(usize, usize)>> {
        let (_, meta) = splice_meta(src)?;
        let mut out = Vec::with_capacity(meta.num_row_groups());
        let mut start = 0usize;
        for rg in meta.row_groups() {
            let n = rg.num_rows() as usize;
            out.push((start, n));
            start += n;
        }
        Ok(out)
    }

    pub fn rows(&self) -> u64 {
        self.rows
    }

    pub fn close(self) -> Result<u64> {
        Ok(self.finish()?.0)
    }

    /// Close, and return the rows and the content hash of the spliced file. The writer
    /// must have been opened with [`SpliceWriter::create_hashed`].
    pub fn close_hashed(self) -> Result<Written> {
        let (rows, digest) = self.finish()?;
        require_digest(rows, digest, "SpliceWriter")
    }

    fn finish(mut self) -> Result<(u64, Option<String>)> {
        let mut digest = None;
        if let Some(w) = self.writer.take() {
            // `into_inner` writes the footer, then hands the sink back so its digest can
            // include the footer's bytes; `close` wrote the same bytes and dropped the sink.
            let sink = w.into_inner().context("closing the spliced parquet file")?;
            digest = sink.finish()?;
        }
        if let Some(t) = self.target.take() {
            t.publish()?;
        }
        Ok((self.rows, digest))
    }
}

/// Rows per internal chunk in [`write_table`].
///
/// A multiple of the parquet writer's 1,024-value write batch, so the encoder sees the
/// same sequence of mini-batches it would see from one big batch, and a divisor of the
/// writer's default 1,048,576-row row group, so the row-group boundaries are where they
/// were. 65,536 rows is ~0.5 MB for an f64 column and ~1.5 MB for a string column.
pub const WRITE_TABLE_CHUNK_ROWS: usize = 1 << 16;

/// One column of [`write_table`] mid-flight: the source `Vec` turned into an iterator so
/// each chunk MOVES its rows out of it. A `String` or an inner `Vec<f32>` is handed to the
/// chunk and freed with the chunk's Arrow arrays, rather than every column being copied
/// into Arrow in full while the source is still resident.
macro_rules! col_chunks {
    ($($v:ident => $t:ty),+ $(,)?) => {
        enum ColChunks {
            $($v(String, std::vec::IntoIter<$t>),)+
            LargeListF32Flat {
                name: String,
                offsets: Vec<i64>,
                values: Vec<f32>,
                row: usize,
            },
        }

        impl ColChunks {
            fn of(c: Col) -> ColChunks {
                match c {
                    $(Col::$v(n, v) => ColChunks::$v(n, v.into_iter()),)+
                    Col::LargeListF32Flat(name, offsets, values) => ColChunks::LargeListF32Flat {
                        name,
                        offsets,
                        values,
                        row: 0,
                    },
                }
            }

            /// The next `k` rows as a `Col` of the same variant and name. Fewer than `k`
            /// only when the column is exhausted, which `write_table` never asks for.
            fn take(&mut self, k: usize) -> Col {
                match self {
                    $(ColChunks::$v(n, it) => Col::$v(n.clone(), it.by_ref().take(k).collect()),)+
                    ColChunks::LargeListF32Flat {
                        name,
                        offsets,
                        values,
                        row,
                    } => {
                        let nrows = offsets.len().saturating_sub(1);
                        let start = (*row).min(nrows);
                        let end = start.saturating_add(k).min(nrows);
                        let base = offsets[start];
                        let v_start = base as usize;
                        let v_end = offsets[end] as usize;
                        let sub_offsets: Vec<i64> =
                            offsets[start..=end].iter().map(|&o| o - base).collect();
                        let sub_values = values[v_start..v_end].to_vec();
                        *row = end;
                        Col::LargeListF32Flat(name.clone(), sub_offsets, sub_values)
                    }
                }
            }
        }
    };
}

col_chunks!(
    I64 => i64,
    I32 => i32,
    U32 => u32,
    F64 => f64,
    F32 => f32,
    Bool => bool,
    Str => String,
    OptF64 => Option<f64>,
    OptF32 => Option<f32>,
    OptI32 => Option<i32>,
    OptStr => Option<String>,
    ListF32 => Vec<f32>,
    ListF64 => Vec<f64>,
    LargeListF32 => Vec<f32>,
);

/// Write columns to a Parquet file. Returns the row count. All columns must
/// share the same length.
///
/// The columns are validated as a set, then encoded in `WRITE_TABLE_CHUNK_ROWS` chunks
/// through [`TableWriter`]. Building ONE record batch for the whole table first, as this
/// used to, meant a second full Arrow copy of every column existed beside the source
/// vectors: on a wide artifact that is a second copy of the whole table, and each column
/// is one very large heap block, which on a grouped run is what the per-process mapping
/// limit counts. Chunking holds one chunk's Arrow arrays instead.
///
/// Rows are written in order and row groups still fall where the parquet writer's default
/// 1,048,576-row maximum puts them (the writer accumulates across chunks; the chunk size
/// divides it), so the file is the same file:
/// `write_table_matches_one_batch_byte_for_byte_on_scalars` asserts exactly that, and
/// `..._row_for_row_on_lists` asserts the rows where the encoder's page boundaries are its
/// own business.
pub fn write_table(path: &str, cols: Vec<Col>) -> Result<u64> {
    write_table_to(TableWriter::new(path), path, cols)?.close()
}

/// [`write_table`], hashing the file as it is written: returns the rows and the content
/// hash [`crate::hash::blake3_file`] would compute, without reading the file back.
pub fn write_table_hashed(path: &str, cols: Vec<Col>) -> Result<Written> {
    write_table_to(TableWriter::new(path).with_content_hash(), path, cols)?.close_hashed()
}

/// Feed `cols` to `w` in [`WRITE_TABLE_CHUNK_ROWS`] chunks, leaving it open.
fn write_table_to(mut w: TableWriter, path: &str, cols: Vec<Col>) -> Result<TableWriter> {
    let nrows = validate_cols(path, &cols)?;
    let mut chunks: Vec<ColChunks> = cols.into_iter().map(ColChunks::of).collect();
    let mut written = 0usize;
    loop {
        let k = (nrows - written).min(WRITE_TABLE_CHUNK_ROWS);
        // A zero-row table still writes its one empty chunk, which fixes the schema, so
        // an empty artifact keeps its columns.
        w.write_cols(chunks.iter_mut().map(|c| c.take(k)).collect())?;
        written += k;
        if written >= nrows {
            break;
        }
    }
    Ok(w)
}

/// [`write_table_hashed`] for a table whose columns are produced chunk by chunk rather than
/// held whole: `chunk(start..end)` returns rows `start..end` of every column, and it is called
/// for exactly the row ranges `write_table` would cut the full columns into
/// (`WRITE_TABLE_CHUNK_ROWS` rows each, a short last one, and one empty range for an empty
/// table). The writer and the sequence of chunks it is handed are therefore the ones
/// `write_table` uses, so the file is byte-identical to `write_table` over the
/// concatenated columns (`write_table_chunked_writes_the_write_table_file`), including the
/// page framing of all-null columns that a different chunking would move
/// (`an_entirely_null_column_keeps_its_rows_but_not_its_page_framing`).
///
/// What it saves is the whole-table columns: the caller builds one chunk at a time, and
/// only one chunk plus the encoder's in-progress row group is resident. Each chunk must
/// declare the same columns and hold `end - start` rows; a mismatch is an error from the
/// writer, as it is for [`TableWriter`]. Returns the rows and the content hash
/// [`crate::hash::blake3_file`] would compute, taken while writing.
pub fn write_table_chunked_hashed(
    path: &str,
    nrows: usize,
    chunk: impl FnMut(std::ops::Range<usize>) -> Result<Vec<Col>>,
) -> Result<Written> {
    write_table_chunked_to(
        TableWriter::new(path).with_content_hash(),
        path,
        nrows,
        chunk,
    )?
    .close_hashed()
}

/// Feed `w` the chunks `chunk` produces for the ranges [`write_table_chunked_hashed`]
/// describes,
/// leaving it open.
fn write_table_chunked_to(
    mut w: TableWriter,
    path: &str,
    nrows: usize,
    mut chunk: impl FnMut(std::ops::Range<usize>) -> Result<Vec<Col>>,
) -> Result<TableWriter> {
    let mut written = 0usize;
    loop {
        let k = (nrows - written).min(WRITE_TABLE_CHUNK_ROWS);
        let cols = chunk(written..written + k)?;
        if let Some(c) = cols.iter().find(|c| c.len() != k) {
            return Err(anyhow!(
                "write_table_chunked: column '{}' of rows {}..{} for {path} has {} rows, expected {k}",
                c.name(),
                written,
                written + k,
                c.len()
            ));
        }
        w.write_cols(cols)?;
        written += k;
        if written >= nrows {
            break;
        }
    }
    Ok(w)
}

/// Incremental typed writer: the chunked counterpart of [`write_table`]. Feed `Vec<Col>`
/// chunks that all declare the same columns (names, types, order) and each chunk is encoded
/// as it arrives, so the resident set is one chunk plus the encoder's in-progress row group
/// instead of the whole table. The arrow writer encodes and compresses pages as rows come in;
/// what stays in memory between flushes is the compressed in-progress row group, which
/// [`TableWriter::with_row_group_rows`] bounds.
///
/// The first chunk fixes the schema (a zero-row chunk is enough), so a caller must write at
/// least one chunk before [`TableWriter::close`]; every later chunk must match it exactly.
/// Rows are stored in write order, so an output written in N chunks reads back identical to
/// the same rows written once with [`write_table`]; only the row-group boundaries differ.
pub struct TableWriter {
    path: String,
    schema: Option<Arc<Schema>>,
    writer: Option<Encoder>,
    target: Option<AtomicPath>,
    rows: u64,
    opts: WriteOptions,
}

impl TableWriter {
    /// Create a writer for `path`. Nothing is opened until the first chunk arrives.
    pub fn new(path: &str) -> TableWriter {
        TableWriter {
            path: path.to_string(),
            schema: None,
            writer: None,
            target: None,
            rows: 0,
            opts: WriteOptions::default(),
        }
    }

    /// Cap the rows per parquet row group (default: the parquet writer's 1,048,576).
    /// Smaller row groups bound the compressed in-progress buffer for wide list columns
    /// (chromatogram traces, spectra peak lists); keep them at tens of thousands of rows
    /// so the footer stays small and readers still get large batches.
    pub fn with_row_group_rows(mut self, rows: usize) -> TableWriter {
        self.opts = self.opts.row_group_rows(rows);
        self
    }

    /// Hash the file as it is written ([`WriteOptions::content_hash`]); close it with
    /// [`TableWriter::close_hashed`] to get the digest.
    pub fn with_content_hash(mut self) -> TableWriter {
        self.opts = self.opts.content_hash();
        self
    }

    /// Encode several row groups at once ([`WriteOptions::row_groups_in_flight`]).
    pub fn with_row_groups_in_flight(mut self, n: usize) -> TableWriter {
        self.opts = self.opts.row_groups_in_flight(n);
        self
    }

    /// Write the column `name` without a dictionary ([`WriteOptions::plain_column`]).
    pub fn with_plain_column(mut self, name: &str) -> TableWriter {
        self.opts = self.opts.plain_column(name);
        self
    }

    /// Record `value` under `key` in the footer ([`WriteOptions::metadata`]).
    pub fn with_metadata(mut self, key: &str, value: &str) -> TableWriter {
        self.opts = self.opts.metadata(key, value);
        self
    }

    /// Append one chunk. Empty chunks are accepted (they only fix or check the schema).
    pub fn write_cols(&mut self, cols: Vec<Col>) -> Result<()> {
        let (schema, batch) = cols_to_batch(&self.path, cols)?;
        match &self.schema {
            None => {
                // Written to a sibling temp path and renamed on `close`, like every other
                // writer here: a chunked artifact is the one most likely to be interrupted
                // part-way, and an abandoned writer takes its temp file with it.
                let target = AtomicPath::new(&self.path)?;
                let file = Sink::create(target.tmp(), self.opts.content_hash)?;
                self.target = Some(target);
                self.writer = Some(Encoder::new(file, schema.clone(), &self.opts)?);
                self.schema = Some(schema);
            }
            Some(first) => {
                if first.as_ref() != schema.as_ref() {
                    return Err(anyhow!(
                        "TableWriter: chunk schema for {} differs from the first chunk\n  first: {:?}\n  chunk: {:?}",
                        self.path,
                        first.fields(),
                        schema.fields()
                    ));
                }
            }
        }
        if batch.num_rows() > 0 {
            self.writer
                .as_mut()
                .expect("writer opened on the first chunk")
                .write(&batch)
                .with_context(|| format!("writing parquet chunk to {}", self.path))?;
            self.rows += batch.num_rows() as u64;
        }
        Ok(())
    }

    /// Rows written so far.
    pub fn rows(&self) -> u64 {
        self.rows
    }

    /// Finish the file (the footer is written here) and return the row count.
    pub fn close(self) -> Result<u64> {
        Ok(self.finish()?.0)
    }

    /// Finish the file and return its rows and content hash, computed while it was written.
    /// The writer must have been built [`TableWriter::with_content_hash`].
    pub fn close_hashed(self) -> Result<Written> {
        let path = self.path.clone();
        let (rows, digest) = self.finish()?;
        require_digest(rows, digest, &format!("TableWriter for {path}"))
    }

    fn finish(mut self) -> Result<(u64, Option<String>)> {
        let w = self.writer.take().ok_or_else(|| {
            anyhow!(
                "TableWriter: no chunk written for {}; write one (possibly empty) chunk to fix the schema",
                self.path
            )
        })?;
        // `finish` writes the footer (the same bytes `close` writes) and returns the sink,
        // whose digest therefore covers the whole file.
        let sink = w
            .finish()
            .with_context(|| format!("closing parquet writer {}", self.path))?;
        let digest = sink.finish()?;
        if let Some(t) = self.target.take() {
            t.publish()?;
        }
        Ok((self.rows, digest))
    }
}

/// Incremental parquet writer: feed `RecordBatch`es one at a time and the rows are encoded
/// and flushed as they arrive, so peak memory is one batch rather than the whole table.
///
/// [`write_table`] and [`write_batches`] both need every column materialised up front, which
/// is fine for ordinary artifacts but not for the rescoring feature matrix - hundreds of
/// columns over millions of rows, where the caller already holds the data once.
pub struct BatchWriter {
    writer: Option<Encoder>,
    rows: u64,
    target: Option<AtomicPath>,
}

impl BatchWriter {
    pub fn new(path: &str, schema: Arc<Schema>) -> Result<BatchWriter> {
        Self::with_options(path, schema, WriteOptions::default())
    }

    /// Like [`BatchWriter::new`], with row groups capped at `rows` rows.
    ///
    /// A reader that iterates the file in batches decodes one row group at a time, so on
    /// a wide table the row-group size IS the reader's working set: at 387 f32 columns
    /// the parquet default of 1,048,576 rows is 1.6 GB decoded per group, regardless of
    /// how small the batches it asks for are. Batches larger than `rows` are split.
    pub fn with_row_group_rows(
        path: &str,
        schema: Arc<Schema>,
        rows: usize,
    ) -> Result<BatchWriter> {
        Self::with_options(path, schema, WriteOptions::new().row_group_rows(rows))
    }

    /// A writer for `path` laid out and accounted for as `opts` says.
    pub fn with_options(
        path: &str,
        schema: Arc<Schema>,
        opts: WriteOptions,
    ) -> Result<BatchWriter> {
        let target = AtomicPath::new(path)?;
        let file = Sink::create(target.tmp(), opts.content_hash)?;
        Ok(BatchWriter {
            writer: Some(Encoder::new(file, schema, &opts)?),
            rows: 0,
            target: Some(target),
        })
    }

    pub fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        self.rows += batch.num_rows() as u64;
        self.writer
            .as_mut()
            .expect("writer closed")
            .write(batch)
            .context("writing parquet batch")?;
        Ok(())
    }

    /// Finish the file and return the row count. Must be called: the footer is written here.
    pub fn close(self) -> Result<u64> {
        Ok(self.finish()?.0)
    }

    /// Finish the file and return its rows and content hash, computed while it was written.
    /// The writer must have been opened with [`WriteOptions::content_hash`].
    pub fn close_hashed(self) -> Result<Written> {
        let (rows, digest) = self.finish()?;
        require_digest(rows, digest, "BatchWriter")
    }

    /// Finish the file and return its rows, and its content hash when the writer was opened
    /// with [`WriteOptions::content_hash`]: for a caller that hashes only some of the files
    /// one code path writes.
    pub fn close_with_digest(self) -> Result<(u64, Option<String>)> {
        self.finish()
    }

    fn finish(mut self) -> Result<(u64, Option<String>)> {
        let mut digest = None;
        if let Some(w) = self.writer.take() {
            let sink = w.finish().context("closing parquet writer")?;
            digest = sink.finish()?;
        }
        if let Some(t) = self.target.take() {
            t.publish()?;
        }
        Ok((self.rows, digest))
    }
}

/// Write pre-built Arrow record batches to a Snappy Parquet file, preserving
/// their schema exactly. Unlike [`write_table`] (which builds columns from typed
/// vecs) this is for passing an existing schema through unchanged, e.g. filtering
/// a scored table by run without re-declaring its column set. Returns the row count.
pub fn write_batches(path: &str, schema: Arc<Schema>, batches: &[RecordBatch]) -> Result<u64> {
    let target = AtomicPath::new(path)?;
    let file = Sink::create(target.tmp(), false)?;
    // The same encoder [`TableWriter`] uses, minus the row-group cap: this path and the
    // chunked one must produce the same file, which
    // `write_table_matches_one_batch_byte_for_byte_on_scalars` asserts.
    let mut writer = Encoder::new(file, schema, &WriteOptions::default())?;
    let mut n = 0u64;
    for b in batches {
        writer.write(b)?;
        n += b.num_rows() as u64;
    }
    writer.finish()?.finish()?;
    target.publish()?;
    Ok(n)
}

/// A read-back table: all batches concatenated logically, accessed by column
/// name with typed getters.
pub struct Table {
    pub schema: Arc<Schema>,
    pub batches: Vec<RecordBatch>,
    pub nrows: usize,
    /// The file this was read from, kept only for error messages.
    ///
    /// Without it, a missing or mistyped column reported `column 'x' not found in [...]`
    /// and dumped up to 390 column names with no indication of WHICH artifact was being
    /// read -- in a pipeline where several tables share most of their schema.
    path: String,
}

/// Row count straight from the parquet footer metadata, without decoding any column
/// data. `Table::read(path)?.nrows` materialises the whole file (hundreds of millions of
/// rows for a fragment library) just to learn its length; use this instead whenever only
/// the count is needed.
pub fn nrows(path: &str) -> Result<u64> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {path}"))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .with_context(|| format!("reading parquet footer {path}"))?;
    Ok(builder.metadata().file_metadata().num_rows() as u64)
}

/// Column names straight from the parquet footer metadata, in file order, without decoding
/// any column data. The counterpart to [`nrows`] for callers that need the schema rather
/// than the contents -- a features/competed artifact carries ~390 columns, so
/// `Table::read(path)?.column_names()` decodes every one of them to answer a question the
/// footer already contains.
pub fn column_names(path: &str) -> Result<Vec<String>> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {path}"))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .with_context(|| format!("reading parquet footer {path}"))?;
    Ok(builder
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect())
}

/// Load `file`'s footer, with every top-level `LargeUtf8` column of its Arrow schema read
/// as `Utf8`. A pyarrow `large_string` column is the same parquet BYTE_ARRAY as a `string`
/// one; only the embedded Arrow schema asks for 64-bit offsets, and a batch never holds
/// 2 GiB of text, so every string reader here (and in the engine) sees one type.
fn load_meta(
    file: &std::fs::File,
    options: ArrowReaderOptions,
) -> parquet::errors::Result<ArrowReaderMetadata> {
    let meta = ArrowReaderMetadata::load(file, options.clone())?;
    let is_large = |f: &Arc<Field>| f.data_type() == &DataType::LargeUtf8;
    if !meta.schema().fields().iter().any(is_large) {
        return Ok(meta);
    }
    let fields: Vec<Field> = meta
        .schema()
        .fields()
        .iter()
        .map(|f| match is_large(f) {
            true => f.as_ref().clone().with_data_type(DataType::Utf8),
            false => f.as_ref().clone(),
        })
        .collect();
    let schema = Arc::new(Schema::new_with_metadata(
        fields,
        meta.schema().metadata().clone(),
    ));
    ArrowReaderMetadata::try_new(meta.metadata().clone(), options.with_schema(schema))
}

impl Table {
    pub fn read(path: &str) -> Result<Table> {
        Self::read_inner(path, None)
    }

    /// Read only the named columns. Every other column is skipped in the parquet reader,
    /// so its pages are never fetched or decoded. Useful for the wide artifacts: a
    /// competed/features table carries ~390 columns and most callers want a handful, but
    /// `read` decodes all of them and holds the batches for the table's lifetime.
    ///
    /// Names not present in the file are ignored (the resulting `Table` simply will not
    /// have them, and the typed getters report the missing column as they always do).
    pub fn read_cols(path: &str, columns: &[&str]) -> Result<Table> {
        Self::read_inner(path, Some(columns))
    }

    fn read_inner(path: &str, columns: Option<&[&str]>) -> Result<Table> {
        let file = std::fs::File::open(path).with_context(|| format!("opening {path}"))?;
        let meta = load_meta(&file, ArrowReaderOptions::default())
            .with_context(|| format!("reading parquet {path}"))?;
        let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(file, meta);
        let builder = match columns {
            None => builder,
            Some(want) => {
                // Map requested names to leaf indices in the parquet schema. A projection
                // mask over root fields is enough here: all artifact columns are flat
                // primitives or a single list level.
                let parquet_schema = builder.parquet_schema();
                let mut roots: Vec<usize> = Vec::new();
                for (i, f) in parquet_schema.root_schema().get_fields().iter().enumerate() {
                    if want.contains(&f.name()) {
                        roots.push(i);
                    }
                }
                let mask = parquet::arrow::ProjectionMask::roots(parquet_schema, roots);
                builder.with_projection(mask)
            }
        };
        let reader = builder.build()?;
        // Take the schema from the READER, not the builder: the builder reports the full
        // file schema, so under a projection it would disagree with the batches (which
        // carry only the selected columns) and the typed getters would resolve a name to
        // the wrong column index.
        let schema = arrow::array::RecordBatchReader::schema(&reader);
        let mut batches = Vec::new();
        let mut nrows = 0;
        for b in reader {
            let b = b?;
            nrows += b.num_rows();
            batches.push(b);
        }
        Ok(Table {
            schema,
            batches,
            nrows,
            path: path.to_string(),
        })
    }

    pub fn column_names(&self) -> Vec<String> {
        self.schema
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect()
    }

    fn idx(&self, name: &str) -> Result<usize> {
        self.schema
            .index_of(name)
            .map_err(|_| missing_column(name, &self.path, &self.column_names()))
    }

    /// Column `name` of every batch, through one of the `push_*` decoders.
    fn decode<T>(
        &self,
        name: &str,
        push: impl Fn(&mut Vec<T>, &ArrayRef, &str) -> Result<()>,
    ) -> Result<Vec<T>> {
        let i = self.idx(name)?;
        let mut out = Vec::with_capacity(self.nrows);
        for b in &self.batches {
            push(&mut out, b.column(i), name)?;
        }
        Ok(out)
    }

    pub fn f64(&self, name: &str) -> Result<Vec<f64>> {
        self.decode(name, push_f64)
    }

    /// An f64 or f32 column as f64: f64 values as stored, f32 values widened exactly
    /// (`f64::from`), a null read as NaN either way. For a column whose stored width
    /// changed between artifact versions, such as the feature columns of
    /// `features.parquet` v2 and `psms_competed.parquet` v4 (docs/15_data_dictionary.md),
    /// so one reader serves both. Any other type is the error [`Table::f64`] gives.
    pub fn f64_widening(&self, name: &str) -> Result<Vec<f64>> {
        self.decode(name, push_f64_widening)
    }

    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        self.decode(name, push_f32)
    }

    pub fn i64(&self, name: &str) -> Result<Vec<i64>> {
        self.decode(name, push_i64)
    }

    pub fn i32(&self, name: &str) -> Result<Vec<i32>> {
        self.decode(name, push_i32)
    }

    pub fn u32(&self, name: &str) -> Result<Vec<u32>> {
        self.decode(name, push_u32)
    }

    pub fn bool(&self, name: &str) -> Result<Vec<bool>> {
        self.decode(name, push_bool)
    }

    pub fn str(&self, name: &str) -> Result<Vec<String>> {
        self.decode(name, push_str)
    }

    /// A string column as `column == value`, row by row: exactly
    /// `self.str(name)?.iter().map(|s| s == value).collect()`, without building the
    /// `String`s. See [`TableFile::str_eq`] for what that costs on a two-valued column.
    pub fn str_eq(&self, name: &str, value: &str) -> Result<Vec<bool>> {
        self.decode(name, |out, col, name| push_str_eq(out, col, name, value))
    }

    pub fn opt_f64(&self, name: &str) -> Result<Vec<Option<f64>>> {
        self.decode(name, push_opt_f64)
    }

    /// [`Table::opt_f64`] for a column stored as f64 or f32 (widened exactly), such as the
    /// window columns of `run_windows` v1 and v2.
    pub fn opt_f64_widening(&self, name: &str) -> Result<Vec<Option<f64>>> {
        self.decode(name, push_opt_f64_widening)
    }

    /// Read an f32 list column. Accepts both `List` (32-bit offsets) and
    /// `LargeList` (64-bit offsets, written by `Col::LargeListF32`) encodings,
    /// so chromatogram artifacts written by either binary read back the same.
    pub fn list_f32(&self, name: &str) -> Result<Vec<Vec<f32>>> {
        self.decode(name, push_list_f32)
    }
}

// ---------------------------------------------------------------------------
// Column decoding shared by `Table` (materialised) and `TableFile` (streaming).
//
// Both read paths must decode identically, because a stage that moves from one to
// the other must see the same values; so the per-array rules live here exactly
// once. Null policy: f64/f32 nulls read as NaN, utf8 nulls as "", integer/bool
// nulls as the underlying buffer value, and `opt_f64` keeps them as `None`.
// ---------------------------------------------------------------------------

fn downcast<'a, T: 'static>(col: &'a ArrayRef, name: &str, what: &str) -> Result<&'a T> {
    col.as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| anyhow!("column '{name}' is not {what}"))
}

fn push_f64(out: &mut Vec<f64>, col: &ArrayRef, name: &str) -> Result<()> {
    let a: &Float64Array = downcast(col, name, "f64")?;
    if a.null_count() == 0 {
        out.extend_from_slice(a.values());
    } else {
        for k in 0..a.len() {
            out.push(if a.is_null(k) { f64::NAN } else { a.value(k) });
        }
    }
    Ok(())
}

/// [`push_f64`], also accepting an f32 column, whose values are widened exactly.
fn push_f64_widening(out: &mut Vec<f64>, col: &ArrayRef, name: &str) -> Result<()> {
    let Some(a) = col.as_any().downcast_ref::<Float32Array>() else {
        return push_f64(out, col, name);
    };
    if a.null_count() == 0 {
        out.extend(a.values().iter().map(|&v| f64::from(v)));
    } else {
        for k in 0..a.len() {
            out.push(if a.is_null(k) {
                f64::NAN
            } else {
                f64::from(a.value(k))
            });
        }
    }
    Ok(())
}

fn push_f32(out: &mut Vec<f32>, col: &ArrayRef, name: &str) -> Result<()> {
    let a: &Float32Array = downcast(col, name, "f32")?;
    if a.null_count() == 0 {
        out.extend_from_slice(a.values());
    } else {
        for k in 0..a.len() {
            out.push(if a.is_null(k) { f32::NAN } else { a.value(k) });
        }
    }
    Ok(())
}

/// The error for a column the table does not have: the file first, then the columns it
/// does have. A long list is still useful, but only once the reader knows which artifact
/// produced it. Shared by the whole-table and the streaming readers so the wording is one.
fn missing_column(name: &str, path: &str, have: &[String]) -> anyhow::Error {
    let shown = if have.len() > 24 {
        format!("{:?} ... and {} more", &have[..24], have.len() - 24)
    } else {
        format!("{have:?}")
    };
    anyhow!(
        "column '{name}' not found in {path} ({} columns: {shown})",
        have.len()
    )
}

/// Reject a NULL in a column read through a non-optional accessor.
///
/// The `Col` enum has `OptF64`, `OptF32`, `OptI32` and `OptStr` for genuinely nullable
/// columns, so a plain accessor is a statement that the column is required. It did not
/// behave like one: `i32`/`i64`/`u32` pushed `a.value(k)` for a null row, which is the
/// raw buffer value and in practice 0, and `str` pushed an empty `String`. Both are
/// silent substitutions of a plausible value for a missing one. The concrete
/// consequence: a null `charge` in an imported library became 0, and a 0 charge reaches
/// an isotope-spacing division in extract. `bool` did not check nulls at all. Shared by
/// the whole-table and the streaming accessors, which is why it is a free function.
fn reject_null(name: &str, row: usize) -> anyhow::Error {
    anyhow!(
        "column '{name}' has a NULL at row {row}, but it is a required column. Nullable \
         columns are written through the Opt* variants and read through the opt_* \
         accessors; a NULL here would otherwise be substituted with 0 or an empty string. \
         Fix or drop the row"
    )
}

/// The same contract as `reject_null`, for a reader that walks Arrow batches itself.
///
/// The streaming library loader reads fragment columns straight from record batches, and
/// `values()` on an Arrow array is the physical buffer: it ignores the validity bitmap,
/// so a NULL reads as 0 or 0.0 and a finiteness check over it proves nothing. Call this
/// on every required column of a batch before touching its values (docs/29 #2).
/// `row_offset` is the absolute row of the batch's first element, so the message names
/// the row a person can find in the file.
pub fn require_no_nulls(
    array: &dyn arrow::array::Array,
    name: &str,
    path: &str,
    row_offset: usize,
) -> Result<()> {
    if array.null_count() == 0 {
        return Ok(());
    }
    let row = (0..array.len()).find(|&i| array.is_null(i)).unwrap_or(0);
    Err(reject_null(name, row_offset + row).context(format!("in {path}")))
}

fn push_i64(out: &mut Vec<i64>, col: &ArrayRef, name: &str) -> Result<()> {
    let a: &Int64Array = downcast(col, name, "i64")?;
    if a.null_count() == 0 {
        out.extend_from_slice(a.values());
    } else {
        for k in 0..a.len() {
            if a.is_null(k) {
                return Err(reject_null(name, out.len()));
            }
            out.push(a.value(k));
        }
    }
    Ok(())
}

fn push_i32(out: &mut Vec<i32>, col: &ArrayRef, name: &str) -> Result<()> {
    let a: &Int32Array = downcast(col, name, "i32")?;
    if a.null_count() == 0 {
        out.extend_from_slice(a.values());
    } else {
        for k in 0..a.len() {
            if a.is_null(k) {
                return Err(reject_null(name, out.len()));
            }
            out.push(a.value(k));
        }
    }
    Ok(())
}

fn push_u32(out: &mut Vec<u32>, col: &ArrayRef, name: &str) -> Result<()> {
    let a: &UInt32Array = downcast(col, name, "u32")?;
    if a.null_count() == 0 {
        out.extend_from_slice(a.values());
    } else {
        for k in 0..a.len() {
            if a.is_null(k) {
                return Err(reject_null(name, out.len()));
            }
            out.push(a.value(k));
        }
    }
    Ok(())
}

fn push_bool(out: &mut Vec<bool>, col: &ArrayRef, name: &str) -> Result<()> {
    let a: &BooleanArray = downcast(col, name, "bool")?;
    // Same `null_count() == 0` fast path as the numeric decoders: on a required column the
    // per-row `is_null` is a validity-bitmap load and a branch for a bit that is always the
    // same. Values and null policy are unchanged.
    if a.null_count() == 0 {
        out.reserve(a.len());
        out.extend(a.values().iter());
    } else {
        for k in 0..a.len() {
            if a.is_null(k) {
                return Err(reject_null(name, out.len()));
            }
            out.push(a.value(k));
        }
    }
    Ok(())
}

fn push_str(out: &mut Vec<String>, col: &ArrayRef, name: &str) -> Result<()> {
    let a: &StringArray = downcast(col, name, "utf8")?;
    for k in 0..a.len() {
        if a.is_null(k) {
            return Err(reject_null(name, out.len()));
        }
        out.push(a.value(k).to_string());
    }
    Ok(())
}

/// Minimum trailing slack before shrinking a flat decoded buffer, so a near-exact
/// Parquet footer hint never triggers a needless multi-GB realloc-copy.
const FLAT_SHRINK_MIN_SLACK_BYTES: usize = 1 << 20; // 1 MiB
/// Shrink when trailing slack exceeds 1 / 16 (6.25%) of allocated capacity.
const FLAT_SHRINK_RATIO_DIV: usize = 16;

#[inline]
fn should_shrink_flat(len_bytes: usize, cap_bytes: usize) -> bool {
    let slack = cap_bytes.saturating_sub(len_bytes);
    slack > FLAT_SHRINK_MIN_SLACK_BYTES && slack.saturating_mul(FLAT_SHRINK_RATIO_DIV) > cap_bytes
}

/// Flat layout: one `String` of concatenated values plus `offsets` (row `r` is
/// `data[offsets[r]..offsets[r + 1]]`). One allocation instead of one per row. Same null
/// policy as `push_str`: a NULL in a required column is an error.
fn push_str_flat(
    offsets: &mut Vec<usize>,
    data: &mut String,
    col: &ArrayRef,
    name: &str,
) -> Result<()> {
    let a: &StringArray = downcast(col, name, "utf8")?;
    if offsets.is_empty() {
        offsets.push(0);
    }
    let len = a.len();
    if len == 0 {
        return Ok(());
    }
    if a.null_count() == 0 {
        let offs = a.value_offsets();
        let start = usize::try_from(offs[0]);
        let end = usize::try_from(offs[len]);
        if let (Ok(s), Ok(e)) = (start, end) {
            if s <= e {
                if let Some(raw) = a.value_data().get(s..e) {
                    // Check monotonicity before mutating buffers; fall through on malformed Arrow.
                    if let Ok(chunk) = std::str::from_utf8(raw) {
                        let base = data.len();
                        let old_off_len = offsets.len();
                        offsets.reserve(len);
                        let mut prev = s;
                        let mut monotonic = true;
                        for &raw_o in &offs[1..=len] {
                            match usize::try_from(raw_o) {
                                Ok(cur) if cur >= prev && cur <= e => {
                                    offsets.push(base + (cur - s));
                                    prev = cur;
                                }
                                _ => {
                                    monotonic = false;
                                    break;
                                }
                            }
                        }
                        if monotonic {
                            data.push_str(chunk);
                            return Ok(());
                        }
                        offsets.truncate(old_off_len);
                    }
                }
            }
        }
    }
    for k in 0..len {
        if a.is_null(k) {
            // `offsets` holds one entry per row pushed plus the leading 0, so this is the
            // same absolute row `push_str` would name.
            return Err(reject_null(name, offsets.len() - 1));
        }
        data.push_str(a.value(k));
        offsets.push(data.len());
    }
    Ok(())
}

/// The equality test of `push_str`'s output against `value`, without the `String` per row.
/// Same null policy: a NULL in a required column is an error, not `false`.
fn push_str_eq(out: &mut Vec<bool>, col: &ArrayRef, name: &str, value: &str) -> Result<()> {
    let a: &StringArray = downcast(col, name, "utf8")?;
    out.reserve(a.len());
    if a.null_count() == 0 {
        for k in 0..a.len() {
            out.push(a.value(k) == value);
        }
    } else {
        for k in 0..a.len() {
            if a.is_null(k) {
                return Err(reject_null(name, out.len()));
            }
            out.push(a.value(k) == value);
        }
    }
    Ok(())
}

/// [`push_opt_f64`] that also takes an f32 column, widened exactly.
fn push_opt_f64_widening(out: &mut Vec<Option<f64>>, col: &ArrayRef, name: &str) -> Result<()> {
    let Some(a) = col.as_any().downcast_ref::<Float32Array>() else {
        return push_opt_f64(out, col, name);
    };
    for k in 0..a.len() {
        out.push((!a.is_null(k)).then(|| f64::from(a.value(k))));
    }
    Ok(())
}

fn push_opt_f64(out: &mut Vec<Option<f64>>, col: &ArrayRef, name: &str) -> Result<()> {
    let a: &Float64Array = downcast(col, name, "f64")?;
    if a.null_count() == 0 {
        out.extend(a.values().iter().copied().map(Some));
    } else {
        for k in 0..a.len() {
            out.push(if a.is_null(k) { None } else { Some(a.value(k)) });
        }
    }
    Ok(())
}

/// Visit each row of an f32 list column (`List` or `LargeList`) as its own f32 slice;
/// an empty slice for a null row (the rows this layer writes are never null, and the
/// readers that use this treat a null row as empty).
fn for_each_list_f32(col: &ArrayRef, name: &str, mut f: impl FnMut(&[f32])) -> Result<()> {
    let list = ListF32::of(col, name)?;
    for k in 0..list.len() {
        f(list.row_slice(k, name)?);
    }
    Ok(())
}

fn push_list_f32(out: &mut Vec<Vec<f32>>, col: &ArrayRef, name: &str) -> Result<()> {
    out.reserve(col.len());
    for_each_list_f32(col, name, |row| out.push(row.to_vec()))
}

/// Flat layout: one values buffer plus `offsets` (row `r` is `values[offsets[r]..offsets[r+1]]`).
/// One allocation instead of one per row. Null rows are empty.
fn push_list_f32_flat(
    offsets: &mut Vec<usize>,
    values: &mut Vec<f32>,
    col: &ArrayRef,
    name: &str,
) -> Result<()> {
    if offsets.is_empty() {
        offsets.push(0);
    }
    let list = ListF32::of(col, name)?;
    let len = list.len();
    if len == 0 {
        return Ok(());
    }
    offsets.reserve(len);
    let all_valid = list.nulls.is_none_or(|n| n.null_count() == 0);
    if all_valid {
        let base = values.len();
        let old_off_len = offsets.len();
        let vlen = list.values.len();
        let first_lo = match &list.offsets {
            ListOffsets::Small(o) => usize::try_from(o[0]).ok(),
            ListOffsets::Large(o) => usize::try_from(o[0]).ok(),
        };
        if let Some(first_lo) = first_lo.filter(|&x| x <= vlen) {
            let mut prev = first_lo;
            let mut contiguous = true;
            for k in 0..len {
                let pair = match &list.offsets {
                    ListOffsets::Small(o) => {
                        (usize::try_from(o[k]).ok(), usize::try_from(o[k + 1]).ok())
                    }
                    ListOffsets::Large(o) => {
                        (usize::try_from(o[k]).ok(), usize::try_from(o[k + 1]).ok())
                    }
                };
                match pair {
                    (Some(lo), Some(hi)) if lo == prev && hi >= lo && hi <= vlen => {
                        offsets.push(base + (hi - first_lo));
                        prev = hi;
                    }
                    _ => {
                        contiguous = false;
                        break;
                    }
                }
            }
            if contiguous {
                values.extend_from_slice(&list.values[first_lo..prev]);
                return Ok(());
            }
            offsets.truncate(old_off_len);
        }
    }
    for k in 0..len {
        let row = list.row_slice(k, name)?;
        values.extend_from_slice(row);
        offsets.push(values.len());
    }
    Ok(())
}

/// The 32- or 64-bit offset buffer of a list column, already sliced to the array's own
/// window by Arrow, so `bounds[k]..bounds[k + 1]` indexes the child's logical values.
enum ListOffsets<'a> {
    Small(&'a [i32]),
    Large(&'a [i64]),
}

/// Borrowed view of an f32 list column (`List` or `LargeList`) for per-row access while
/// iterating a batch. [`ListF32::row_slice`] is row `k` as a borrowed `&[f32]`,
/// [`ListF32::append_row`] copies it into a caller-owned flat buffer, and
/// [`ListF32::row`] is the owned `Vec<f32>`. A null row is empty in all three.
///
/// The offsets, the child's values and the validity bitmap are resolved ONCE, in
/// [`ListF32::of`], because they are the same for every row of the batch. Reaching a row
/// through `ListArray::value(k)` instead returns an owned `ArrayRef`, which is an
/// `Arc::new(PrimitiveArray)` heap allocation plus an atomic refcount bump on the shared
/// values buffer, per row, thrown away immediately after the copy.
///
/// Measured (`bench_list_view_against_the_per_row_arrayref`, 200,000 rows of 40 values,
/// both arms copying into the same pre-reserved buffer): 7.1-7.4 ms against 14.3-14.8 ms,
/// so 2.0x and 36-37 ns per row. Two list columns (`rt`, `intensity`) are read twice per
/// run, by features and then by quant, which is 108 M rows on the HYE benchmark's 27 M
/// chromatogram rows (about 4 s) and 2.15 billion on the immuno run's 537 M (about 78 s),
/// plus the same number of contended refcount operations. It is also exactly the
/// one-heap-block-per-item pattern the per-process mapping-limit investigation named.
///
/// TWO THINGS ARE NOT BACKWARD-COMPATIBLE, and neither is a values change.
///
/// 1. This was `pub enum ListF32 { Small(&ListArray), Large(&LargeListArray) }`, and those
///    variants were part of the published surface of `mumdia-io` 0.4.0. It is now a struct
///    with private fields, so an external crate that matched on the variants no longer
///    compiles. Nothing in this repository did: the only uses are `ListF32::of` in
///    `stages/features.rs` and `stages/quant.rs`.
/// 2. `of` downcasts the child array eagerly, so a list column whose inner type is not f32
///    is refused HERE rather than at the first non-null row. For every column this engine
///    writes that is the same error at a different moment, but a foreign list column with
///    zero rows, or with every row null, used to decode as empty rows and is now an error
///    ("list '...' inner is not f32"). Failing on the schema rather than silently returning
///    empty traces is the better behaviour, which is why it is kept, but it IS a change,
///    and `a_non_f32_list_is_refused` pins the new one.
pub struct ListF32<'a> {
    offsets: ListOffsets<'a>,
    values: &'a [f32],
    nulls: Option<&'a arrow::buffer::NullBuffer>,
    len: usize,
}

impl<'a> ListF32<'a> {
    pub fn of(col: &'a ArrayRef, name: &str) -> Result<ListF32<'a>> {
        fn child<'b>(v: &'b ArrayRef, name: &str) -> Result<&'b [f32]> {
            // The physical values buffer, as the per-row path already read it: the inner
            // validity bitmap is ignored here exactly as it was before.
            Ok(v.as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| anyhow!("list '{name}' inner is not f32"))?
                .values())
        }
        if let Some(a) = col.as_any().downcast_ref::<LargeListArray>() {
            Ok(ListF32 {
                offsets: ListOffsets::Large(a.value_offsets()),
                values: child(a.values(), name)?,
                nulls: a.nulls(),
                len: a.len(),
            })
        } else if let Some(a) = col.as_any().downcast_ref::<ListArray>() {
            Ok(ListF32 {
                offsets: ListOffsets::Small(a.value_offsets()),
                values: child(a.values(), name)?,
                nulls: a.nulls(),
                len: a.len(),
            })
        } else {
            Err(anyhow!("column '{name}' is not a list"))
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Row `k` as a borrowed slice of the batch's own values buffer; empty for a null row.
    ///
    /// The offsets come from the file, so they are checked rather than trusted: a corrupt
    /// pair names the column and the row instead of panicking on the slice.
    pub fn row_slice(&self, k: usize, name: &str) -> Result<&'a [f32]> {
        if self.nulls.is_some_and(|n| n.is_null(k)) {
            return Ok(&[]);
        }
        let (lo, hi) = match &self.offsets {
            ListOffsets::Small(o) => (o[k] as usize, o[k + 1] as usize),
            ListOffsets::Large(o) => (o[k] as usize, o[k + 1] as usize),
        };
        self.values.get(lo..hi).ok_or_else(|| {
            anyhow!(
                "list '{name}' row {k} spans {lo}..{hi} of a {} value buffer",
                self.values.len()
            )
        })
    }

    /// Append row `k` to `out` and return the number of values appended (0 for a null
    /// row). The caller keeps one flat buffer plus its own offsets, so a column of tens
    /// of millions of short traces costs one allocation instead of one per row, which
    /// [`ListF32::row`] cannot avoid.
    pub fn append_row(&self, k: usize, out: &mut Vec<f32>, name: &str) -> Result<usize> {
        let row = self.row_slice(k, name)?;
        out.extend_from_slice(row);
        Ok(row.len())
    }

    /// Row `k` as an owned `Vec<f32>`; a null row is empty.
    pub fn row(&self, k: usize, name: &str) -> Result<Vec<f32>> {
        Ok(self.row_slice(k, name)?.to_vec())
    }
}

/// The decode type a string column is read as through [`TableFile::batches_dict`].
pub fn dict_utf8_type() -> DataType {
    DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8))
}

/// One batch of a required string column, seen through its dictionary when the reader
/// produced one ([`TableFile::batches_dict`]) and as plain values otherwise.
///
/// The point is the dictionary case. A low-cardinality column (fragment names, protein
/// accessions, labels) repeats a few hundred values across hundreds of millions of rows,
/// and the parquet writer stores it dictionary-encoded. Read as `Utf8`, arrow expands
/// every row back into its own copy of the text, and an interner then hashes that copy
/// once per row. Read as `Dictionary(Int32, Utf8)`, a row is an `i32` key into the
/// batch's value array, so a per-batch memo resolves each distinct key once
/// ([`StrInterner`]). Row values are the same strings either way.
pub enum StrBatch<'a> {
    Plain(&'a StringArray),
    Dict {
        keys: &'a [i32],
        /// Validity of the keys. The key slot of a NULL row holds an arbitrary value, which
        /// need not be an index into `values` at all.
        key_nulls: Option<&'a arrow::buffer::NullBuffer>,
        values: &'a StringArray,
    },
}

impl<'a> StrBatch<'a> {
    /// `None` when the column is neither `Utf8` nor `Dictionary(Int32, Utf8)`, so the
    /// caller can name the column in its own error.
    pub fn of(col: &'a ArrayRef) -> Option<StrBatch<'a>> {
        if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
            return Some(StrBatch::Plain(a));
        }
        let d = col
            .as_any()
            .downcast_ref::<arrow::array::DictionaryArray<arrow::datatypes::Int32Type>>()?;
        let values = d.values().as_any().downcast_ref::<StringArray>()?;
        Some(StrBatch::Dict {
            keys: d.keys().values(),
            key_nulls: d.keys().nulls(),
            values,
        })
    }
}

/// Dense ids for strings in FIRST-APPEARANCE order: the first distinct value interned is
/// id 0, the next new one id 1, and so on, exactly what a `HashMap<String, id>` filled
/// row by row produces. [`StrInterner::row`] adds a per-batch memo over a dictionary
/// batch's keys, so a dictionary-encoded column costs one hash per distinct key per batch
/// instead of one per row; since a string's id never changes once assigned, the memo
/// cannot reorder anything.
#[derive(Default)]
pub struct StrInterner {
    ids: std::collections::HashMap<String, u32>,
    values: Vec<String>,
    /// Key -> id for the current dictionary batch, `u32::MAX` for "not yet resolved".
    memo: Vec<u32>,
}

impl StrInterner {
    pub fn new() -> StrInterner {
        StrInterner::default()
    }

    /// Id of `s`, assigning the next one if it is new.
    pub fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.ids.get(s) {
            return id;
        }
        let id = u32::try_from(self.values.len()).expect("fewer than 2^32 distinct strings");
        self.ids.insert(s.to_owned(), id);
        self.values.push(s.to_owned());
        id
    }

    /// Reset the key memo for a new batch. Call it once per batch, before
    /// [`StrInterner::row`] is used on that batch.
    pub fn begin(&mut self, col: &StrBatch) {
        if let StrBatch::Dict { values, .. } = col {
            self.memo.clear();
            self.memo.resize(values.len(), u32::MAX);
        }
    }

    /// Id of row `k` of `col`, `None` when the row's value is NULL: a NULL key, a key that is
    /// no index into the dictionary (negative or past its end, which only a malformed Arrow
    /// producer writes and which used to index out of bounds), or a dictionary VALUE that
    /// is NULL, the one case a validity check on the column cannot see.
    pub fn row(&mut self, col: &StrBatch, k: usize) -> Option<u32> {
        match col {
            StrBatch::Plain(a) => {
                if a.is_null(k) {
                    return None;
                }
                Some(self.intern(a.value(k)))
            }
            StrBatch::Dict {
                keys,
                key_nulls,
                values,
            } => {
                if key_nulls.is_some_and(|n| n.is_null(k)) {
                    return None;
                }
                let key = usize::try_from(keys[k])
                    .ok()
                    .filter(|&i| i < values.len())?;
                match self.memo.get(key).copied() {
                    Some(id) if id != u32::MAX => Some(id),
                    _ => {
                        if values.is_null(key) {
                            return None;
                        }
                        let id = self.intern(values.value(key));
                        if let Some(m) = self.memo.get_mut(key) {
                            *m = id;
                        }
                        Some(id)
                    }
                }
            }
        }
    }

    /// Distinct values interned so far.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The distinct values, indexed by id.
    pub fn values(&self) -> &[String] {
        &self.values
    }

    pub fn into_values(self) -> Vec<String> {
        self.values
    }
}

/// Rows per decoded batch for scalar columns (a batch is ~0.5 MB of f64).
const SCALAR_BATCH_ROWS: usize = 1 << 16;
/// Rows per decoded batch for list columns, whose rows are hundreds of values each.
const LIST_BATCH_ROWS: usize = 1 << 12;

/// Streaming record-batch iterator over a parquet file (see [`TableFile::batches`]).
/// One batch is resident at a time; nothing is retained across `next` calls.
pub struct BatchReader {
    inner: Decoder,
    schema: Arc<Schema>,
}

/// How a [`BatchReader`] decodes: one reader over the whole projection, or one reader per
/// contiguous group of projected columns whose batches are decoded concurrently and joined
/// column-wise (docs/03_io_layer.md, "Parallel decode").
enum Decoder {
    Single(parquet::arrow::arrow_reader::ParquetRecordBatchReader),
    Groups {
        readers: Vec<parquet::arrow::arrow_reader::ParquetRecordBatchReader>,
        pool: Option<Arc<crate::codec::CodecPool>>,
        done: bool,
    },
}

impl BatchReader {
    /// Schema of the batches this reader yields (the projected columns, in file order).
    pub fn schema(&self) -> Arc<Schema> {
        self.schema.clone()
    }

    /// Readers this scan decodes with: 1 for the single reader, else the column groups.
    pub fn decode_groups(&self) -> usize {
        match &self.inner {
            Decoder::Single(_) => 1,
            Decoder::Groups { readers, .. } => readers.len(),
        }
    }
}

impl Iterator for BatchReader {
    type Item = Result<RecordBatch>;
    fn next(&mut self) -> Option<Self::Item> {
        let (readers, pool, done) = match &mut self.inner {
            Decoder::Single(r) => {
                return r
                    .next()
                    .map(|r| r.map_err(|e| anyhow!("reading parquet batch: {e}")))
            }
            Decoder::Groups {
                readers,
                pool,
                done,
            } => (readers, pool, done),
        };
        if *done {
            return None;
        }
        use rayon::prelude::*;
        // Every group reader has the same row groups, selection and batch size, so each
        // yields the same rows per batch; only the columns differ. From inside the codec
        // pool, or while the codec pool is saturated, the groups are decoded in turn on this
        // thread (`crate::codec::claim`).
        type Part = Option<std::result::Result<RecordBatch, arrow::error::ArrowError>>;
        let parts: Vec<Part> = match crate::codec::claim(pool) {
            Some(turn) => {
                let mut moved = std::mem::take(readers);
                let (returned, parts) = turn.run(move || {
                    let parts = moved.par_iter_mut().map(|r| r.next()).collect();
                    (moved, parts)
                });
                *readers = returned;
                parts
            }
            None => readers.iter_mut().map(|r| r.next()).collect(),
        };
        if parts.iter().all(|p| p.is_none()) {
            *done = true;
            return None;
        }
        let mut columns: Vec<ArrayRef> = Vec::with_capacity(self.schema.fields().len());
        let mut rows: Option<usize> = None;
        for part in parts {
            let batch = match part {
                Some(Ok(b)) => b,
                Some(Err(e)) => {
                    *done = true;
                    return Some(Err(anyhow!("reading parquet batch: {e}")));
                }
                None => {
                    *done = true;
                    return Some(Err(anyhow!(
                        "reading parquet batch: the column groups of one scan ended at \
                         different rows"
                    )));
                }
            };
            if *rows.get_or_insert(batch.num_rows()) != batch.num_rows() {
                *done = true;
                return Some(Err(anyhow!(
                    "reading parquet batch: the column groups of one scan returned {} and {} \
                     rows",
                    rows.unwrap_or(0),
                    batch.num_rows()
                )));
            }
            columns.extend(batch.columns().iter().cloned());
        }
        Some(
            RecordBatch::try_new(self.schema.clone(), columns)
                .map_err(|e| anyhow!("joining parquet column groups: {e}")),
        )
    }
}

/// Automatic parallel decode ([`ScanOptions::decode_threads`] `None`) gives each column
/// group at least this much compressed data over the scan, so a small file or a narrow
/// projection keeps the single reader.
pub const MIN_DECODE_GROUP_BYTES: u64 = 4 << 20;

/// Column groups of an automatic scan ([`ScanOptions::decode_threads`] `None`) over
/// `bytes()` of compressed data: one reader from inside the codec pool (see `crate::codec`),
/// else [`crate::codec::codec_threads`] groups of at least [`MIN_DECODE_GROUP_BYTES`] each.
fn automatic_decode_groups(bytes: impl FnOnce() -> u64) -> usize {
    if crate::codec::in_codec_pool() {
        return 1;
    }
    crate::codec::codec_threads().min((bytes() / MIN_DECODE_GROUP_BYTES).max(1) as usize)
}

/// How [`TableFile::scan`] gets the bytes to the decoder. The default is the plain reader
/// every getter uses: one `File`, pages fetched one at a time.
#[derive(Clone, Debug, Default)]
pub struct ScanOptions {
    /// Decode the projected columns with up to this many readers, one per contiguous
    /// group of root columns, on the codec pool ([`crate::codec`]), and join each batch
    /// column-wise. The batches are the single reader's batches exactly, so this is on by
    /// default: `None` picks [`crate::codec::codec_threads`] groups, fewer when the
    /// projection has fewer root columns or less than [`MIN_DECODE_GROUP_BYTES`] of data
    /// per group, and the single reader from inside the codec pool. `Some(1)` is the single
    /// reader always; `Some(k)` asks for k groups whatever the size.
    /// `MUMDIA_PARQUET_DECODE_THREADS=k` replaces `None` with `Some(k)` process-wide.
    pub decode_threads: Option<usize>,
}

impl ScanOptions {
    /// These options with [`ScanOptions::decode_threads`] set to `threads`.
    pub fn with_decode_threads(mut self, threads: usize) -> ScanOptions {
        self.decode_threads = Some(threads.max(1));
        self
    }
}

/// Everything a record-batch reader over one file is built from, owned, so the same reader
/// can be built on another thread.
#[derive(Clone)]
struct ReadSpec {
    path: String,
    meta: ArrowReaderMetadata,
    selection: Option<RowSpan>,
    /// Sorted, unique root columns; `None` reads every column.
    roots: Option<Vec<usize>>,
    batch_size: usize,
    /// `(rows, keep)` runs over the handle's rows ([`TableFile::batches_selected`] on a
    /// whole file).
    runs: Option<Vec<(usize, bool)>>,
}

impl ReadSpec {
    /// The row groups the reader decodes, in reading order.
    fn row_groups(&self) -> Vec<usize> {
        match &self.selection {
            Some(span) => span.row_groups.clone(),
            None => (0..self.meta.metadata().num_row_groups()).collect(),
        }
    }

    /// The projected root columns in file order, each with the compressed bytes of its
    /// column chunks in the selected row groups.
    fn root_bytes(&self) -> Vec<(usize, u64)> {
        let meta = self.meta.metadata();
        let descr = meta.file_metadata().schema_descr();
        let n_roots = descr.root_schema().get_fields().len();
        let mut bytes = vec![0u64; n_roots];
        let row_groups = self.row_groups();
        for c in 0..descr.num_columns() {
            let root = descr.get_column_root_idx(c);
            bytes[root] += row_groups
                .iter()
                .map(|&rg| meta.row_group(rg).column(c).compressed_size().max(0) as u64)
                .sum::<u64>();
        }
        (0..n_roots)
            .filter(|r| match &self.roots {
                None => true,
                Some(want) => want.binary_search(r).is_ok(),
            })
            .map(|r| (r, bytes[r]))
            .collect()
    }

    /// Split the projected roots into at most `k` contiguous groups of about equal bytes.
    fn column_groups(&self, k: usize) -> Vec<Vec<usize>> {
        let roots = self.root_bytes();
        let k = k.clamp(1, roots.len().max(1));
        let total: u64 = roots.iter().map(|&(_, b)| b).sum();
        let mut groups: Vec<Vec<usize>> = vec![Vec::new()];
        let mut acc = 0u64;
        for (i, &(root, b)) in roots.iter().enumerate() {
            let left = roots.len() - i;
            let open = k - groups.len();
            // Close the current group once it holds its share, or when every remaining
            // root is needed to give each remaining group one.
            let share = total * groups.len() as u64 / k as u64;
            if !groups.last().is_some_and(|g| g.is_empty())
                && open > 0
                && (acc >= share || left <= open)
            {
                groups.push(Vec::new());
            }
            groups.last_mut().expect("one group").push(root);
            acc += b;
        }
        groups.retain(|g| !g.is_empty());
        groups
    }

    fn build(&self) -> Result<parquet::arrow::arrow_reader::ParquetRecordBatchReader> {
        let file =
            std::fs::File::open(&self.path).with_context(|| format!("opening {}", self.path))?;
        self.build_with(file)
    }

    fn build_with<T: parquet::file::reader::ChunkReader + 'static>(
        &self,
        input: T,
    ) -> Result<parquet::arrow::arrow_reader::ParquetRecordBatchReader> {
        // The footer the handle parsed at `open`, not a fresh parse: a typed getter is one
        // call to this, and a stage reads a dozen columns.
        let mut builder =
            ParquetRecordBatchReaderBuilder::new_with_metadata(input, self.meta.clone())
                .with_batch_size(self.batch_size);
        if let Some(runs) = &self.runs {
            // On a span, the runs cover the span's rows, which are the selected row groups'
            // rows less the span's own front and back skips.
            let (before, after) = self
                .selection
                .as_ref()
                .map_or((0, 0), |s| (s.skip_before, s.skip_after));
            let mut sel: Vec<RowSelector> = Vec::with_capacity(runs.len() + 2);
            if before > 0 {
                sel.push(RowSelector::skip(before));
            }
            sel.extend(runs.iter().filter(|r| r.0 > 0).map(|&(n, keep)| {
                if keep {
                    RowSelector::select(n)
                } else {
                    RowSelector::skip(n)
                }
            }));
            if after > 0 {
                sel.push(RowSelector::skip(after));
            }
            if let Some(span) = &self.selection {
                builder = builder.with_row_groups(span.row_groups.clone());
            }
            builder = builder.with_row_selection(RowSelection::from(sel));
        } else if let Some(span) = &self.selection {
            // The selection counts rows of the SELECTED row groups only, front to back, so
            // it is skip / take / skip over exactly the groups named here.
            let mut sel = Vec::with_capacity(3);
            if span.skip_before > 0 {
                sel.push(RowSelector::skip(span.skip_before));
            }
            sel.push(RowSelector::select(span.take));
            if span.skip_after > 0 {
                sel.push(RowSelector::skip(span.skip_after));
            }
            builder = builder
                .with_row_groups(span.row_groups.clone())
                .with_row_selection(RowSelection::from(sel));
        }
        if let Some(roots) = &self.roots {
            let mask =
                parquet::arrow::ProjectionMask::roots(builder.parquet_schema(), roots.clone());
            builder = builder.with_projection(mask);
        }
        Ok(builder.build()?)
    }
}

/// A parquet table opened by its footer only: schema and row count are known up front,
/// nothing is decoded until asked, and every typed getter streams just its own column,
/// batch by batch, straight into the returned `Vec`.
///
/// This is the low-memory counterpart of [`Table`]. `Table::read` decodes the whole file
/// into Arrow batches and each getter then copies its column out of them, so during a
/// stage's load phase the table exists twice (Arrow plus owned `Vec`s). With `TableFile`
/// the peak for a column is the output `Vec` plus one decoded batch, and columns a stage
/// never asks for are never fetched. Getters share their decoding rules with `Table`
/// (the `push_*` helpers above), so a stage moved from one to the other reads the same
/// values, including the null policy.
///
/// Use [`TableFile::for_each_batch`] when a stage wants several columns row by row
/// without materialising any of them, or when it can keep a subset of rows only.
pub struct TableFile {
    path: String,
    /// Arrow schema of the file, from the parquet footer.
    pub schema: Arc<Schema>,
    /// Row count from the parquet footer, or the span's row count for a partial open.
    pub nrows: usize,
    /// The parsed parquet footer, held for the life of the handle.
    ///
    /// Every reader this handle builds reuses it instead of re-reading and re-parsing the
    /// footer from disk, which is what [`ParquetRecordBatchReaderBuilder::try_new`] does
    /// each time it is called. The footer is not small on the library tables -- a
    /// 1.7-billion-row fragment table has ~13,000 row groups, and one
    /// `ColumnChunkMetaData` with statistics per column per group -- and it was being
    /// parsed once per open, once per `row_group_stats` and once per typed getter, so
    /// reading nine columns of one band cost ten parses. Measured on a 13,000-row-group,
    /// six-column, 1.3-million-row file: 26.6 ms per parse against 118 ms for the whole f64
    /// column, so every getter was paying about a fifth of its own cost again for a footer
    /// it already had. Cloning it into a span ([`TableFile::span`]) is an `Arc` clone.
    meta: ArrowReaderMetadata,
    /// `Some` when the table was opened on a row span ([`TableFile::open_rows`]): the row
    /// groups that cover the span and the selection that trims them to it. Every getter and
    /// batch reader applies it, so a partial table behaves as a smaller file.
    selection: Option<RowSpan>,
    /// `meta` was read with the offset index asked for ([`TableFile::with_offset_index`]),
    /// whether or not the file carries one. Without this a file that has none looked like
    /// a footer still to be read, and every [`TableFile::batches_selected`] read it again.
    offset_index_tried: bool,
    /// Shared lazy cache of this file's offset-indexed footer, cloned by `Arc` into every
    /// span and part derived from the handle so [`TableFile::row_parts`] and
    /// [`TableFile::batches_selected`] parse the offset index from disk at most once per
    /// opened file instead of retaining one full footer copy per span.
    offset_index_cache: Arc<std::sync::Mutex<OffsetIndexCache>>,
}

/// Shared lazy state of the offset-indexed footer for one opened file.
#[derive(Default)]
enum OffsetIndexCache {
    #[default]
    Unloaded,
    Loaded(ArrowReaderMetadata),
    Absent,
}

/// A contiguous row span of a parquet file: the row groups that cover it, in file order,
/// and how many rows to skip at the front of the first and the back of the last.
#[derive(Clone, Debug)]
struct RowSpan {
    row_groups: Vec<usize>,
    skip_before: usize,
    take: usize,
    skip_after: usize,
}

/// Whether row group `g` of `meta` carries an offset index (page locations) for every
/// column, which is what lets a reader skip the pages before a row range.
fn has_offset_index(meta: &ParquetMetaData, g: usize) -> bool {
    let n_cols = meta.row_group(g).num_columns();
    let index = meta.page_index_for_row_group(g);
    n_cols > 0 && (0..n_cols).all(|c| index.page_locations(c).is_some_and(|l| !l.is_empty()))
}

/// The offset index of every row group and column, in the nested shape parquet 59 returned
/// from `ParquetMetaData::offset_index` (parquet 60 serves it per row group). `None` when the
/// footer's offset index was not loaded. Used by tests that walk all of it.
pub fn offset_index_table(
    meta: &ParquetMetaData,
) -> Option<Vec<Vec<parquet::file::page_index::offset_index::OffsetIndexMetaData>>> {
    if !meta.page_index().is_some_and(|p| p.has_offset_indexes()) {
        return None;
    }
    Some(
        (0..meta.num_row_groups())
            .map(|g| {
                let index = meta.page_index_for_row_group(g);
                (0..meta.row_group(g).num_columns())
                    .filter_map(|c| index.offset_index(c).cloned())
                    .collect()
            })
            .collect(),
    )
}

/// Per-row-group facts a caller can plan a partial read from without decoding anything:
/// the row count and the writer's min/max statistics of one numeric column, as f64.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowGroupStats {
    pub rows: usize,
    /// `None` when the writer recorded no statistics for the column.
    pub min: Option<f64>,
    pub max: Option<f64>,
}

impl RowGroupStats {
    /// Whether every group carries statistics and the groups are in non-decreasing order
    /// of the column, i.e. the file is sorted by it at row-group granularity. That is the
    /// precondition for reading a value range as a contiguous run of row groups.
    pub fn sorted_by_column(stats: &[RowGroupStats]) -> bool {
        stats.iter().all(|s| s.min.is_some() && s.max.is_some())
            && stats.windows(2).all(|w| w[0].max <= w[1].min)
    }
}

/// Per-row-group footer statistics for a list-of-float root column, read with zero extra
/// disk I/O from the handle's cached Parquet metadata.
#[derive(Clone, Copy, Debug)]
pub struct ListRowGroupStats {
    pub rows: usize,
    pub num_values: u64,
    pub null_count: Option<u64>,
    pub min_f32: Option<f32>,
    pub max_f32: Option<f32>,
}

impl ListRowGroupStats {
    /// Footer estimate of non-null leaf values in this row group.
    #[inline]
    pub fn non_null_est(&self) -> u64 {
        let nulls = self.null_count.unwrap_or(0).min(self.num_values);
        self.num_values.saturating_sub(nulls)
    }
}

impl TableFile {
    /// Open `path` and read its footer. No column data is decoded. The parsed footer is
    /// kept on the handle, so every getter, batch reader and [`TableFile::span`] taken
    /// from it reads the file without parsing the footer again.
    pub fn open(path: &str) -> Result<TableFile> {
        TableFile::open_with(path, ArrowReaderOptions::default())
    }

    fn open_with(path: &str, options: ArrowReaderOptions) -> Result<TableFile> {
        let file = std::fs::File::open(path).with_context(|| format!("opening {path}"))?;
        let meta =
            load_meta(&file, options).with_context(|| format!("reading parquet footer {path}"))?;
        let nrows = meta.metadata().file_metadata().num_rows().max(0) as usize;
        let schema = meta.schema().clone();
        Ok(TableFile {
            path: path.to_string(),
            schema,
            nrows,
            meta,
            selection: None,
            offset_index_tried: false,
            offset_index_cache: Arc::new(std::sync::Mutex::new(OffsetIndexCache::Unloaded)),
        })
    }

    /// This handle's rows cut at the file's row-group boundaries, in row order: one span
    /// per row group it covers, each clipped to the handle. Concatenated, the parts' rows
    /// are this handle's rows. Empty for an empty handle.
    pub fn row_group_parts(&self) -> Result<Vec<TableFile>> {
        let (first, n) = self.file_row_range();
        let meta = self.meta.metadata();
        let mut parts = Vec::new();
        let mut start = 0usize;
        for g in 0..meta.num_row_groups() {
            let rows = meta.row_group(g).num_rows().max(0) as usize;
            let (s, e) = (start.max(first), (start + rows).min(first + n));
            if s < e {
                parts.push(self.span_on(&self.meta, s, e - s, self.offset_index_tried)?);
            }
            start += rows;
        }
        Ok(parts)
    }

    /// Open only the rows `[first_row, first_row + n_rows)` of `path`. The row groups that
    /// cover the span are the only ones ever decoded and a row selection trims the first
    /// and last of them, so a getter costs the span's rows plus at most one row group of
    /// decoding at each end. `nrows` is `n_rows`; the span must lie inside the file.
    ///
    /// This is what lets a stage load one slice of a sorted table: a library's precursors
    /// are ordered by m/z with row-aligned ids, so an isolation-window group is a row span,
    /// and the group's search never holds the rest of the library.
    pub fn open_rows(path: &str, first_row: usize, n_rows: usize) -> Result<TableFile> {
        TableFile::open(path)?.span(first_row, n_rows)
    }

    /// The row span `[first_row, first_row + n_rows)` of an ALREADY-OPEN handle, reusing
    /// the footer this handle has already parsed. [`TableFile::open_rows`] is this plus the
    /// open, and is the right call for a single span; this is the right call for a grouped
    /// search, which cuts one library into many bands and would otherwise re-read and
    /// re-parse a ~13,000-row-group footer for each band of each stage.
    ///
    /// Spans do not nest: take every span from the whole-file handle.
    pub fn span(&self, first_row: usize, n_rows: usize) -> Result<TableFile> {
        if self.selection.is_some() {
            anyhow::bail!(
                "TableFile::span: {} is already a row span; take spans from the whole-file \
                 handle so their rows are file rows",
                self.path
            );
        }
        self.span_on(&self.meta, first_row, n_rows, self.offset_index_tried)
    }

    /// The span `[first_row, first_row + n_rows)` of the FILE, read through `meta` (this
    /// handle's footer, or the same footer with its offset index loaded: `indexed` says
    /// which).
    fn span_on(
        &self,
        meta_handle: &ArrowReaderMetadata,
        first_row: usize,
        n_rows: usize,
        indexed: bool,
    ) -> Result<TableFile> {
        let path = &self.path;
        let meta: &ParquetMetaData = meta_handle.metadata();
        let total = meta.file_metadata().num_rows().max(0) as usize;
        if first_row.saturating_add(n_rows) > total {
            anyhow::bail!(
                "row span {first_row}..{} lies outside {path}, which has {total} rows",
                first_row.saturating_add(n_rows)
            );
        }
        let mut row_groups = Vec::new();
        let mut skip_before = 0usize;
        let mut covered = 0usize;
        let mut start = 0usize;
        for i in 0..meta.num_row_groups() {
            let rows = meta.row_group(i).num_rows().max(0) as usize;
            let end = start + rows;
            if n_rows > 0 && end > first_row && start < first_row + n_rows {
                if row_groups.is_empty() {
                    skip_before = first_row - start;
                }
                row_groups.push(i);
                covered += rows;
            }
            start = end;
        }
        let skip_after = covered.saturating_sub(skip_before + n_rows);
        Ok(TableFile {
            path: self.path.clone(),
            schema: self.schema.clone(),
            nrows: n_rows,
            meta: meta_handle.clone(),
            selection: Some(RowSpan {
                row_groups,
                skip_before,
                take: n_rows,
                skip_after,
            }),
            offset_index_tried: indexed,
            offset_index_cache: Arc::clone(&self.offset_index_cache),
        })
    }

    /// The file rows this handle reads, as `(first, nrows)`.
    fn file_row_range(&self) -> (usize, usize) {
        match &self.selection {
            None => (0, self.nrows),
            Some(span) => {
                let meta = self.meta.metadata();
                let before: usize = (0..span.row_groups.first().copied().unwrap_or(0))
                    .map(|i| meta.row_group(i).num_rows().max(0) as usize)
                    .sum();
                (before + span.skip_before, span.take)
            }
        }
    }

    /// Split this handle's rows into at most about `max_parts` contiguous parts for
    /// parallel decoding, in row order: concatenating the parts' rows gives this handle's
    /// rows, row for row. Every part is a handle of its own (a span of the file), so each
    /// can be read on its own thread with its own reader.
    ///
    /// Parts follow the file's layout, because a part that begins inside a page makes its
    /// reader decode that page up to the part's first row:
    ///
    /// - Row-group boundaries are always usable, and consecutive small row groups are
    ///   merged until a part holds about `nrows / max_parts` rows.
    /// - A row group larger than that is split further ONLY when the file carries an
    ///   offset index for it, which the engine's own writer does. The parts' readers are
    ///   then built on the footer with that index loaded, so a reader skips the pages
    ///   before its range instead of decoding them; each part boundary costs at most one
    ///   partly decoded page per column. Without an offset index (pyarrow writes none by
    ///   default) a split would make part `k` decode `k` parts' worth of pages before its
    ///   own, so such a row group stays whole.
    ///
    /// One part (a span of the whole handle) when `max_parts <= 1` or the handle is empty.
    pub fn row_parts(&self, max_parts: usize) -> Result<Vec<TableFile>> {
        let (first, n) = self.file_row_range();
        let max_parts = max_parts.max(1);
        let whole = || -> Result<Vec<TableFile>> {
            Ok(vec![match self.selection {
                None => self.span_on(&self.meta, 0, self.nrows, self.offset_index_tried)?,
                Some(_) => self.span_on(&self.meta, first, n, self.offset_index_tried)?,
            }])
        };
        if max_parts == 1 || n == 0 {
            return whole();
        }
        let target = n.div_ceil(max_parts).max(1);
        let meta = self.meta.metadata();
        // Row groups the handle covers, as file-row segments clipped to the handle.
        let mut segs: Vec<(usize, usize, usize)> = Vec::new(); // (group, start, end)
        let mut start = 0usize;
        for g in 0..meta.num_row_groups() {
            let rows = meta.row_group(g).num_rows().max(0) as usize;
            let (s, e) = (start.max(first), (start + rows).min(first + n));
            if s < e {
                segs.push((g, s, e));
            }
            start += rows;
        }
        // The offset index is read at most once per opened file (shared across spans via
        // `offset_index_cache`), and only when some covered group is worth splitting.
        let needs_split = segs.iter().any(|&(_, s, e)| e - s > target);
        let indexed: Option<ArrowReaderMetadata> = if needs_split {
            self.get_or_load_offset_index()?
        } else {
            None
        };
        let split_ok = |g: usize| {
            indexed
                .as_ref()
                .is_some_and(|m| has_offset_index(m.metadata(), g))
        };
        // Pieces: whole segments, or equal sub-ranges of an indexed large one.
        let mut pieces: Vec<(usize, usize, bool)> = Vec::new(); // (start, end, from a split)
        for &(g, s, e) in &segs {
            let len = e - s;
            if len > target && split_ok(g) {
                let k = len.div_ceil(target);
                for i in 0..k {
                    let (a, b) = (s + len * i / k, s + len * (i + 1) / k);
                    if a < b {
                        pieces.push((a, b, true));
                    }
                }
            } else {
                pieces.push((s, e, false));
            }
        }
        // Merge consecutive pieces greedily up to the target size.
        let mut parts: Vec<(usize, usize, bool)> = Vec::new();
        for (a, b, split) in pieces {
            match parts.last_mut() {
                Some(last) if last.1 == a && last.1 - last.0 < target && b - last.0 <= target => {
                    last.1 = b;
                    last.2 |= split;
                }
                _ => parts.push((a, b, split)),
            }
        }
        if parts.len() <= 1 {
            return whole();
        }
        parts
            .into_iter()
            .map(|(a, b, split)| match (&indexed, split) {
                (Some(m), true) => self.span_on(m, a, b - a, true),
                _ => self.span_on(&self.meta, a, b - a, self.offset_index_tried),
            })
            .collect()
    }

    /// Row count and min/max statistics of a numeric column per row group, in file order,
    /// from the footer this handle already holds -- no file access at all. Integer and
    /// floating columns are reported as f64; unsigned integers are read back through their
    /// logical type so a value above `i32::MAX` is not returned as its two's-complement
    /// image.
    ///
    /// On a span handle these are the statistics of the WHOLE file, as they always were:
    /// the caller plans a span from them.
    pub fn row_group_stats(&self, name: &str) -> Result<Vec<RowGroupStats>> {
        let meta: &ParquetMetaData = self.meta.metadata();
        // The column's position, from the file's schema: once, not by a search of every
        // row group's columns, and also on a file with no row group, where a missing
        // column used to come back as an empty list of statistics.
        let descr = meta.file_metadata().schema_descr();
        let j = (0..descr.num_columns())
            .find(|&j| descr.column(j).name() == name)
            .ok_or_else(|| missing_column(name, &self.path, &self.column_names()))?;
        let mut out = Vec::with_capacity(meta.num_row_groups());
        for i in 0..meta.num_row_groups() {
            let rg = meta.row_group(i);
            let col = rg.column(j);
            let unsigned = matches!(
                col.column_descr().logical_type_ref(),
                Some(LogicalType::Integer(t)) if !t.is_signed
            );
            let (min, max) = match col.statistics() {
                Some(Statistics::Double(s)) => (s.min_opt().copied(), s.max_opt().copied()),
                Some(Statistics::Float(s)) => (
                    s.min_opt().map(|v| f64::from(*v)),
                    s.max_opt().map(|v| f64::from(*v)),
                ),
                Some(Statistics::Int32(s)) => {
                    let conv = |v: &i32| {
                        if unsigned {
                            f64::from(*v as u32)
                        } else {
                            f64::from(*v)
                        }
                    };
                    (s.min_opt().map(conv), s.max_opt().map(conv))
                }
                Some(Statistics::Int64(s)) => {
                    let conv = |v: &i64| {
                        if unsigned {
                            *v as u64 as f64
                        } else {
                            *v as f64
                        }
                    };
                    (s.min_opt().map(conv), s.max_opt().map(conv))
                }
                _ => (None, None),
            };
            out.push(RowGroupStats {
                rows: rg.num_rows().max(0) as usize,
                min,
                max,
            });
        }
        Ok(out)
    }

    /// Value count, null count, and float min/max statistics of a list-of-float root column
    /// per row group, in file order, from the footer this handle already holds (zero extra
    /// disk I/O).
    ///
    /// On a span handle these are the statistics of the WHOLE file.
    pub fn row_group_list_stats(&self, root_name: &str) -> Result<Vec<ListRowGroupStats>> {
        let meta: &ParquetMetaData = self.meta.metadata();
        let descr = meta.file_metadata().schema_descr();
        let roots = descr.root_schema().get_fields();
        let root_idx = roots
            .iter()
            .position(|f| f.name() == root_name)
            .ok_or_else(|| missing_column(root_name, &self.path, &self.column_names()))?;
        let leaf_idx = (0..descr.num_columns())
            .find(|&c| descr.get_column_root_idx(c) == root_idx)
            .ok_or_else(|| missing_column(root_name, &self.path, &self.column_names()))?;
        let mut out = Vec::with_capacity(meta.num_row_groups());
        for i in 0..meta.num_row_groups() {
            let rg = meta.row_group(i);
            let col = rg.column(leaf_idx);
            let num_values = col.num_values().max(0) as u64;
            let (null_count, min_f32, max_f32) = match col.statistics() {
                Some(Statistics::Float(s)) => (
                    s.null_count_opt(),
                    s.min_opt().copied(),
                    s.max_opt().copied(),
                ),
                Some(s) => (s.null_count_opt(), None, None),
                None => (None, None, None),
            };
            out.push(ListRowGroupStats {
                rows: rg.num_rows().max(0) as usize,
                num_values,
                null_count,
                min_f32,
                max_f32,
            });
        }
        Ok(out)
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn column_names(&self) -> Vec<String> {
        self.schema
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect()
    }

    /// Rows of each row group of the file, in file order, from the footer this handle
    /// holds. On a span handle these are still the whole file's row groups.
    pub fn row_group_rows(&self) -> Vec<usize> {
        let meta: &ParquetMetaData = self.meta.metadata();
        (0..meta.num_row_groups())
            .map(|i| meta.row_group(i).num_rows().max(0) as usize)
            .collect()
    }

    /// Whether every parquet leaf column is REQUIRED (maximum definition level 0). Then no
    /// value in the file can be null, whatever the Arrow schema in its metadata claims.
    pub fn all_leaves_required(&self) -> bool {
        self.meta
            .metadata()
            .file_metadata()
            .schema_descr()
            .columns()
            .iter()
            .all(|c| c.max_def_level() == 0)
    }

    /// Whether column `name` exists in this file and cannot contain a NULL in any row
    /// covered by this handle: either every Parquet leaf descriptor of `name` is `REQUIRED`
    /// (`max_def_level() == 0`), this handle covers zero rows, or every covered row group
    /// records `null_count == 0` in its footer statistics. Returns `Ok(false)` when the
    /// column is absent or any covered row group lacks a zero null count.
    pub fn column_proven_non_null(&self, name: &str) -> Result<bool> {
        let meta = self.meta.metadata();
        let descr = meta.file_metadata().schema_descr();
        let Some(root_idx) = descr
            .root_schema()
            .get_fields()
            .iter()
            .position(|f| f.name() == name)
        else {
            return Ok(false);
        };
        let mut found_leaf = false;
        for c in 0..descr.num_columns() {
            if descr.get_column_root_idx(c) != root_idx {
                continue;
            }
            found_leaf = true;
            if self.nrows == 0 || descr.column(c).max_def_level() == 0 {
                continue;
            }
            let leaf_non_null = match &self.selection {
                Some(span) => span.row_groups.iter().all(|&g| {
                    meta.row_group(g)
                        .column(c)
                        .statistics()
                        .and_then(|s| s.null_count_opt())
                        == Some(0)
                }),
                None => (0..meta.num_row_groups()).all(|g| {
                    meta.row_group(g)
                        .column(c)
                        .statistics()
                        .and_then(|s| s.null_count_opt())
                        == Some(0)
                }),
            };
            if !leaf_non_null {
                return Ok(false);
            }
        }
        Ok(found_leaf)
    }

    pub fn has_column(&self, name: &str) -> bool {
        self.schema.index_of(name).is_ok()
    }

    /// The value the writer recorded under `key` in the footer's key-value metadata
    /// ([`WriteOptions::metadata`]), or `None` when it recorded none.
    pub fn metadata_value(&self, key: &str) -> Option<String> {
        self.meta
            .metadata()
            .file_metadata()
            .key_value_metadata()?
            .iter()
            .find(|kv| kv.key == key)
            .and_then(|kv| kv.value.clone())
    }

    fn idx(&self, name: &str) -> Result<usize> {
        self.schema
            .index_of(name)
            .map_err(|_| missing_column(name, &self.path, &self.column_names()))
    }

    /// Stream the file as record batches of at most `batch_size` rows. `columns` projects
    /// to the named root columns (all columns when `None`); a name that is not in the file
    /// is an error, unlike [`Table::read_cols`] which silently drops it. Batches carry the
    /// projected columns in FILE order, so look them up by name (`batch.schema().index_of`)
    /// rather than by the order of `columns`.
    pub fn batches(&self, columns: Option<&[&str]>, batch_size: usize) -> Result<BatchReader> {
        self.scan(columns, batch_size, &ScanOptions::default())
    }

    /// As [`TableFile::batches`], with every column named in `dict` that the file stores as
    /// `Utf8` decoded as `Dictionary(Int32, Utf8)` ([`dict_utf8_type`]) instead, so its
    /// batches can be read through [`StrBatch`]. A named column of any other type is read as
    /// usual, which leaves the caller's own type check to reject it exactly as before.
    ///
    /// The row values do not change: a dictionary-encoded parquet column is handed over
    /// with its dictionary, and a plain-encoded one (a writer's dictionary fallback) gets a
    /// dictionary computed per batch by the reader.
    pub fn batches_dict(
        &self,
        columns: Option<&[&str]>,
        batch_size: usize,
        dict: &[&str],
    ) -> Result<BatchReader> {
        self.scan_dict(columns, batch_size, dict, &ScanOptions::default())
    }

    /// [`TableFile::batches_dict`] under explicit read options.
    pub fn scan_dict(
        &self,
        columns: Option<&[&str]>,
        batch_size: usize,
        dict: &[&str],
        opts: &ScanOptions,
    ) -> Result<BatchReader> {
        let mut spec = self.read_spec(columns, batch_size)?;
        if let Some(meta) = self.dict_meta(dict)? {
            spec.meta = meta;
        }
        self.scan_spec(spec, opts)
    }

    /// The footer with the `dict` columns' arrow type switched to a dictionary, or `None`
    /// when none of them is a `Utf8` column of this file.
    fn dict_meta(&self, dict: &[&str]) -> Result<Option<ArrowReaderMetadata>> {
        let mut changed = false;
        let fields: Vec<Field> = self
            .schema
            .fields()
            .iter()
            .map(|f| {
                if dict.contains(&f.name().as_str()) && f.data_type() == &DataType::Utf8 {
                    changed = true;
                    f.as_ref().clone().with_data_type(dict_utf8_type())
                } else {
                    f.as_ref().clone()
                }
            })
            .collect();
        if !changed {
            return Ok(None);
        }
        let schema = Arc::new(Schema::new_with_metadata(
            fields,
            self.schema.metadata().clone(),
        ));
        let meta = ArrowReaderMetadata::try_new(
            self.meta.metadata().clone(),
            ArrowReaderOptions::new().with_schema(schema),
        )
        .with_context(|| format!("dictionary read of {}", self.path))?;
        Ok(Some(meta))
    }

    /// Stream only the rows `runs` keeps, in row order: `runs` is `(rows, keep)` pairs
    /// covering this handle's rows (the whole file, or a span's rows) front to back. The
    /// reader uses the footer's offset index, so where the file carries one (the engine's
    /// writer writes it) it skips the pages that hold no kept row instead of decoding and
    /// discarding them. The footer is read again with that index unless this handle already
    /// holds it ([`TableFile::with_offset_index`], and every span taken from such a handle).
    pub fn batches_selected(
        &self,
        columns: Option<&[&str]>,
        batch_size: usize,
        runs: &[(usize, bool)],
    ) -> Result<BatchReader> {
        self.scan_selected(columns, batch_size, runs, &ScanOptions::default())
    }

    /// [`TableFile::batches_selected`] under explicit read options.
    pub fn scan_selected(
        &self,
        columns: Option<&[&str]>,
        batch_size: usize,
        runs: &[(usize, bool)],
        opts: &ScanOptions,
    ) -> Result<BatchReader> {
        let covered: usize = runs.iter().map(|r| r.0).sum();
        if covered != self.nrows {
            anyhow::bail!(
                "TableFile::scan_selected: the selection covers {covered} rows of {}, which \
                 has {}",
                self.path,
                self.nrows
            );
        }
        let meta = self
            .get_or_load_offset_index()?
            .unwrap_or_else(|| self.meta.clone());
        let mut spec = self.read_spec(columns, batch_size)?;
        spec.meta = meta;
        spec.runs = Some(runs.to_vec());
        self.scan_spec(spec, opts)
    }

    /// The footer of this handle's file with its offset index loaded.
    fn load_offset_index(&self) -> Result<ArrowReaderMetadata> {
        let file =
            std::fs::File::open(&self.path).with_context(|| format!("opening {}", self.path))?;
        load_meta(
            &file,
            ArrowReaderOptions::new().with_offset_index_policy(PageIndexPolicy::Optional),
        )
        .with_context(|| format!("reading parquet offset index {}", self.path))
    }

    /// Return this file's offset-indexed footer if present, loading it from disk at most once
    /// across `self` and all spans/parts cloned from it. Returns `Ok(None)` when the file has
    /// no offset index (without retaining a duplicate unindexed footer).
    fn get_or_load_offset_index(&self) -> Result<Option<ArrowReaderMetadata>> {
        if self
            .meta
            .metadata()
            .page_index()
            .is_some_and(|p| p.has_offset_indexes())
        {
            return Ok(Some(self.meta.clone()));
        }
        let mut guard = self
            .offset_index_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        match &*guard {
            OffsetIndexCache::Loaded(m) => return Ok(Some(m.clone())),
            OffsetIndexCache::Absent => return Ok(None),
            OffsetIndexCache::Unloaded => {}
        }
        if self.offset_index_tried {
            *guard = OffsetIndexCache::Absent;
            return Ok(None);
        }
        let m = self.load_offset_index()?;
        if m.metadata()
            .page_index()
            .is_some_and(|p| p.has_offset_indexes())
        {
            *guard = OffsetIndexCache::Loaded(m.clone());
            Ok(Some(m))
        } else {
            *guard = OffsetIndexCache::Absent;
            Ok(None)
        }
    }

    /// This whole-file handle with the footer's offset index loaded, read once: spans taken
    /// from it share it, so [`TableFile::batches_selected`] and [`TableFile::row_parts`] on
    /// many spans do not read the footer again for each. Reads the same rows and values as
    /// this handle.
    pub fn with_offset_index(&self) -> Result<TableFile> {
        if self.selection.is_some() {
            anyhow::bail!(
                "TableFile::with_offset_index: {} is a row span; take it from the whole file",
                self.path
            );
        }
        let meta = self
            .get_or_load_offset_index()?
            .unwrap_or_else(|| self.meta.clone());
        Ok(TableFile {
            path: self.path.clone(),
            schema: self.schema.clone(),
            nrows: self.nrows,
            meta,
            selection: None,
            offset_index_tried: true,
            offset_index_cache: Arc::clone(&self.offset_index_cache),
        })
    }

    /// [`TableFile::batches`] under explicit read options. With [`ScanOptions::default`]
    /// this is `batches` exactly. The batches are identical whatever the options: the same
    /// rows, the same row-group boundaries, the same values, because the options change
    /// only how the bytes reach the decoder.
    pub fn scan(
        &self,
        columns: Option<&[&str]>,
        batch_size: usize,
        opts: &ScanOptions,
    ) -> Result<BatchReader> {
        let spec = self.read_spec(columns, batch_size)?;
        self.scan_spec(spec, opts)
    }

    /// The reader for `spec` under `opts`: the body of [`TableFile::scan`], shared with
    /// [`TableFile::batches_dict`] and [`TableFile::batches_selected`], which change only
    /// the footer or the row selection the spec carries. Every column group applies the
    /// same footer and selection, so the groups still yield the same rows per batch.
    fn scan_spec(&self, spec: ReadSpec, opts: &ScanOptions) -> Result<BatchReader> {
        // `MUMDIA_PARQUET_DECODE_THREADS` stands in for an automatic setting, so a whole run
        // can be decoded through column groups of any size, small artifacts included, to
        // check end to end that its outputs do not move.
        let requested = opts.decode_threads.or_else(|| {
            std::env::var("MUMDIA_PARQUET_DECODE_THREADS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
        });
        let k = match requested {
            Some(k) => k.max(1),
            None => automatic_decode_groups(|| spec.root_bytes().iter().map(|&(_, b)| b).sum()),
        };
        let groups = if k > 1 {
            spec.column_groups(k)
        } else {
            Vec::new()
        };
        if groups.len() <= 1 {
            let reader = spec.build()?;
            // Schema from the READER: under a projection it carries only the selected
            // columns.
            let schema = arrow::array::RecordBatchReader::schema(&reader);
            return Ok(BatchReader {
                inner: Decoder::Single(reader),
                schema,
            });
        }
        let readers = groups
            .into_iter()
            .map(|roots| {
                ReadSpec {
                    roots: Some(roots),
                    ..spec.clone()
                }
                .build()
            })
            .collect::<Result<Vec<_>>>()?;
        let mut fields = Vec::with_capacity(self.schema.fields().len());
        for r in &readers {
            let s = arrow::array::RecordBatchReader::schema(r);
            fields.extend(s.fields().iter().cloned());
        }
        let metadata = arrow::array::RecordBatchReader::schema(&readers[0])
            .metadata()
            .clone();
        Ok(BatchReader {
            inner: Decoder::Groups {
                readers,
                pool: crate::codec::codec_pool(),
                done: false,
            },
            schema: Arc::new(Schema::new_with_metadata(fields, metadata)),
        })
    }

    /// The root columns `columns` names, sorted and unique, or `None` for every column.
    fn projection_roots(&self, columns: Option<&[&str]>) -> Result<Option<Vec<usize>>> {
        let Some(want) = columns else {
            return Ok(None);
        };
        let parquet_schema = self.meta.metadata().file_metadata().schema_descr();
        let fields = parquet_schema.root_schema().get_fields();
        let mut roots: Vec<usize> = Vec::with_capacity(want.len());
        for w in want {
            let i = fields
                .iter()
                .position(|f| f.name() == *w)
                .ok_or_else(|| anyhow!("column '{w}' not found in {:?}", self.column_names()))?;
            roots.push(i);
        }
        roots.sort_unstable();
        roots.dedup();
        Ok(Some(roots))
    }

    fn read_spec(&self, columns: Option<&[&str]>, batch_size: usize) -> Result<ReadSpec> {
        Ok(ReadSpec {
            path: self.path.clone(),
            meta: self.meta.clone(),
            selection: self.selection.clone(),
            roots: self.projection_roots(columns)?,
            batch_size: batch_size.max(1),
            runs: None,
        })
    }

    /// Run `f` over every batch of the projected `columns` (all when `None`). One batch is
    /// resident at a time.
    pub fn for_each_batch(
        &self,
        columns: Option<&[&str]>,
        batch_size: usize,
        mut f: impl FnMut(&RecordBatch) -> Result<()>,
    ) -> Result<()> {
        for b in self.batches(columns, batch_size)? {
            f(&b?)?;
        }
        Ok(())
    }

    fn column(&self, name: &str, batch_size: usize) -> Result<BatchReader> {
        self.idx(name)?;
        self.batches(Some(&[name]), batch_size)
    }

    /// Column `name`, `batch_size` rows at a time, through one of the `push_*` decoders.
    fn decode<T>(
        &self,
        name: &str,
        batch_size: usize,
        push: impl Fn(&mut Vec<T>, &ArrayRef, &str) -> Result<()>,
    ) -> Result<Vec<T>> {
        let mut out = Vec::with_capacity(self.nrows);
        for b in self.column(name, batch_size)? {
            push(&mut out, b?.column(0), name)?;
        }
        Ok(out)
    }

    pub fn f64(&self, name: &str) -> Result<Vec<f64>> {
        self.decode(name, SCALAR_BATCH_ROWS, push_f64)
    }

    /// [`Table::f64_widening`] for the streaming reader: an f64 column as stored, an f32
    /// column widened exactly, a null as NaN.
    pub fn f64_widening(&self, name: &str) -> Result<Vec<f64>> {
        self.decode(name, SCALAR_BATCH_ROWS, push_f64_widening)
    }

    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        self.decode(name, SCALAR_BATCH_ROWS, push_f32)
    }

    pub fn i64(&self, name: &str) -> Result<Vec<i64>> {
        self.decode(name, SCALAR_BATCH_ROWS, push_i64)
    }

    pub fn i32(&self, name: &str) -> Result<Vec<i32>> {
        self.decode(name, SCALAR_BATCH_ROWS, push_i32)
    }

    pub fn u32(&self, name: &str) -> Result<Vec<u32>> {
        self.decode(name, SCALAR_BATCH_ROWS, push_u32)
    }

    pub fn bool(&self, name: &str) -> Result<Vec<bool>> {
        self.decode(name, SCALAR_BATCH_ROWS, push_bool)
    }

    pub fn str(&self, name: &str) -> Result<Vec<String>> {
        self.decode(name, SCALAR_BATCH_ROWS, push_str)
    }

    /// A string column as `column == value`, row by row: exactly
    /// `self.str(name)?.iter().map(|s| s == value).collect()`, without building the
    /// `String`s.
    ///
    /// For the two-valued columns -- `label` is "target" or "decoy" on every row of a
    /// 203-million-row precursor table -- `str` returns one `String` per row: a 24-byte
    /// spine plus its own heap block, so about 4.9 GB of spine and 203 million live
    /// allocations to carry one bit per row. This returns the bit: one byte per row and one
    /// allocation. The null policy is `str`'s, so a NULL is still refused rather than
    /// quietly reading as `false`.
    pub fn str_eq(&self, name: &str, value: &str) -> Result<Vec<bool>> {
        self.decode(name, SCALAR_BATCH_ROWS, |out, col, name| {
            push_str_eq(out, col, name, value)
        })
    }

    /// A string column as one dense id per row plus the distinct values, in
    /// first-appearance order ([`StrInterner`]): `values[ids[r]]` is row `r`.
    ///
    /// For a column with few distinct values and many rows -- a protein accession column,
    /// or `label` -- [`TableFile::str`] builds one `String` per row: 24 bytes of spine plus
    /// a heap block each, 203 million of them on the full precursor library. This is 4
    /// bytes per row and one `String` per distinct value, and it reads the column through
    /// its dictionary, so the text is not even expanded per row. Same null policy as `str`:
    /// a NULL is refused, naming the row.
    pub fn str_interned(&self, name: &str) -> Result<(Vec<u32>, Vec<String>)> {
        self.idx(name)?;
        let mut ids = Vec::with_capacity(self.nrows);
        let mut interner = StrInterner::new();
        for b in self.batches_dict(Some(&[name]), SCALAR_BATCH_ROWS, &[name])? {
            let b = b?;
            let col = b.column(0);
            let view = StrBatch::of(col).ok_or_else(|| anyhow!("column '{name}' is not utf8"))?;
            if col.null_count() > 0 {
                let row = (0..col.len()).find(|&i| col.is_null(i)).unwrap_or(0);
                return Err(reject_null(name, ids.len() + row));
            }
            interner.begin(&view);
            for k in 0..col.len() {
                match interner.row(&view, k) {
                    Some(id) => ids.push(id),
                    None => return Err(reject_null(name, ids.len())),
                }
            }
        }
        Ok((ids, interner.into_values()))
    }

    pub fn opt_f64(&self, name: &str) -> Result<Vec<Option<f64>>> {
        self.decode(name, SCALAR_BATCH_ROWS, push_opt_f64)
    }

    /// [`TableFile::opt_f64`] for a column stored as f64 or f32 (widened exactly).
    pub fn opt_f64_widening(&self, name: &str) -> Result<Vec<Option<f64>>> {
        self.decode(name, SCALAR_BATCH_ROWS, push_opt_f64_widening)
    }

    /// Read a nullable utf8 column; a null cell is `None`.
    pub fn opt_str(&self, name: &str) -> Result<Vec<Option<String>>> {
        self.decode(name, SCALAR_BATCH_ROWS, |out, col, name| {
            let a: &StringArray = downcast(col, name, "utf8")?;
            out.extend((0..a.len()).map(|k| (!a.is_null(k)).then(|| a.value(k).to_string())));
            Ok(())
        })
    }

    /// Read a nullable i32 column; a null cell is `None`.
    pub fn opt_i32(&self, name: &str) -> Result<Vec<Option<i32>>> {
        self.decode(name, SCALAR_BATCH_ROWS, |out, col, name| {
            let a: &Int32Array = downcast(col, name, "i32")?;
            out.extend((0..a.len()).map(|k| (!a.is_null(k)).then(|| a.value(k))));
            Ok(())
        })
    }

    /// Read a nullable f32 column; a null cell is `None`.
    pub fn opt_f32(&self, name: &str) -> Result<Vec<Option<f32>>> {
        self.decode(name, SCALAR_BATCH_ROWS, |out, col, name| {
            let a: &Float32Array = downcast(col, name, "f32")?;
            out.extend((0..a.len()).map(|k| (!a.is_null(k)).then(|| a.value(k))));
            Ok(())
        })
    }

    /// Read an f32 list column (`List` or `LargeList`) as one `Vec` per row.
    pub fn list_f32(&self, name: &str) -> Result<Vec<Vec<f32>>> {
        self.decode(name, LIST_BATCH_ROWS, push_list_f32)
    }

    /// Estimated total decoded UTF-8 byte length of column `name` across the rows covered
    /// by this handle, from the cached Parquet footer metadata (zero extra disk I/O).
    ///
    /// Sums `uncompressed_size` across covered row groups, subtracting `4 * rg_rows` when
    /// `dictionary_page_offset().is_none()` to strip plain `BYTE_ARRAY` length prefixes, and
    /// scales by `self.nrows / covered_rows` on spans (saturating safely). Returns `Ok(0)`
    /// for empty handles or non-UTF-8 columns so callers such as [`TableFile::str_flat`] can
    /// pass the result straight to `String::with_capacity`.
    pub fn utf8_uncompressed_bytes_hint(&self, name: &str) -> Result<usize> {
        let col_idx = self.idx(name)?;
        let dt = self.schema.field(col_idx).data_type();
        let is_utf8 = match dt {
            DataType::Utf8 | DataType::LargeUtf8 => true,
            DataType::Dictionary(_, v) => {
                matches!(v.as_ref(), DataType::Utf8 | DataType::LargeUtf8)
            }
            _ => false,
        };
        if self.nrows == 0 || !is_utf8 {
            return Ok(0);
        }
        let meta = self.meta.metadata();
        let descr = meta.file_metadata().schema_descr();
        let root_idx = descr
            .root_schema()
            .get_fields()
            .iter()
            .position(|f| f.name() == name)
            .ok_or_else(|| missing_column(name, &self.path, &self.column_names()))?;
        let leaf_idx = (0..descr.num_columns())
            .find(|&c| descr.get_column_root_idx(c) == root_idx)
            .ok_or_else(|| missing_column(name, &self.path, &self.column_names()))?;
        let mut total_bytes = 0u64;
        let mut covered_rows = 0u64;
        let mut add_rg = |g: usize| {
            let rg = meta.row_group(g);
            let rg_rows = rg.num_rows().max(0) as u64;
            let col = rg.column(leaf_idx);
            let raw = col.uncompressed_size().max(0) as u64;
            let adj = if col.dictionary_page_offset().is_none() {
                raw.saturating_sub(rg_rows.saturating_mul(4))
            } else {
                raw
            };
            total_bytes = total_bytes.saturating_add(adj);
            covered_rows = covered_rows.saturating_add(rg_rows);
        };
        match &self.selection {
            Some(span) => {
                for &g in &span.row_groups {
                    add_rg(g);
                }
            }
            None => {
                for g in 0..meta.num_row_groups() {
                    add_rg(g);
                }
            }
        }
        if covered_rows == 0 {
            return Ok(0);
        }
        let nrows = self.nrows as u128;
        let covered = u128::from(covered_rows);
        let scaled = if nrows < covered {
            u128::from(total_bytes).saturating_mul(nrows) / covered
        } else {
            u128::from(total_bytes)
        };
        Ok(usize::try_from(scaled).unwrap_or(usize::MAX))
    }

    /// Estimated total decoded `f32` element count of a `List<Float32>` or
    /// `LargeList<Float32>` root column across the rows covered by this handle, from the
    /// cached Parquet footer metadata (zero extra disk I/O).
    ///
    /// Sums `num_values - null_count` (or `num_values` when null statistics are absent)
    /// over covered row groups, scaling by `self.nrows / covered_rows` on spans. Returns
    /// `Ok(0)` for empty handles or non-f32-list columns; errors on missing columns.
    pub fn list_f32_values_hint(&self, name: &str) -> Result<usize> {
        let col_idx = self.idx(name)?;
        let dt = self.schema.field(col_idx).data_type();
        let is_list_f32 = match dt {
            DataType::List(item) | DataType::LargeList(item) => {
                matches!(item.data_type(), DataType::Float32)
            }
            _ => false,
        };
        if self.nrows == 0 || !is_list_f32 {
            return Ok(0);
        }
        let meta = self.meta.metadata();
        let descr = meta.file_metadata().schema_descr();
        let root_idx = descr
            .root_schema()
            .get_fields()
            .iter()
            .position(|f| f.name() == name)
            .ok_or_else(|| missing_column(name, &self.path, &self.column_names()))?;
        let leaf_idx = (0..descr.num_columns())
            .find(|&c| descr.get_column_root_idx(c) == root_idx)
            .ok_or_else(|| missing_column(name, &self.path, &self.column_names()))?;
        let mut total_vals = 0u64;
        let mut covered_rows = 0u64;
        let mut add_rg = |g: usize| {
            let rg = meta.row_group(g);
            let rg_rows = rg.num_rows().max(0) as u64;
            let col = rg.column(leaf_idx);
            let num_values = col.num_values().max(0) as u64;
            let non_null = match col.statistics().and_then(|s| s.null_count_opt()) {
                Some(nulls) => num_values.saturating_sub(nulls.min(num_values)),
                None => num_values,
            };
            total_vals = total_vals.saturating_add(non_null);
            covered_rows = covered_rows.saturating_add(rg_rows);
        };
        match &self.selection {
            Some(span) => {
                for &g in &span.row_groups {
                    add_rg(g);
                }
            }
            None => {
                for g in 0..meta.num_row_groups() {
                    add_rg(g);
                }
            }
        }
        if covered_rows == 0 {
            return Ok(0);
        }
        let nrows = self.nrows as u128;
        let covered = u128::from(covered_rows);
        let scaled = if nrows < covered {
            u128::from(total_vals).saturating_mul(nrows) / covered
        } else {
            u128::from(total_vals)
        };
        Ok(usize::try_from(scaled).unwrap_or(usize::MAX))
    }

    /// Read a string column into one buffer plus `nrows + 1` byte offsets (row `r` is
    /// `data[offsets[r]..offsets[r + 1]]`, always a char boundary because whole values are
    /// concatenated): one allocation for the column instead of one `String` per row.
    ///
    /// The counterpart of [`TableFile::list_f32_flat`] for the high-cardinality string
    /// columns, where an equality test will not do. `peptidoform` and `protein` on a
    /// 203-million-row precursor library are 203 million live allocations and 4.9 GB of
    /// `String` spine through [`TableFile::str`] before a byte of text; here they are one
    /// `Vec` and one `String`. Same null policy as `str`.
    pub fn str_flat(&self, name: &str) -> Result<(Vec<usize>, String)> {
        let mut offsets = Vec::with_capacity(self.nrows + 1);
        let mut data = String::with_capacity(self.utf8_uncompressed_bytes_hint(name)?);
        for b in self.column(name, SCALAR_BATCH_ROWS)? {
            push_str_flat(&mut offsets, &mut data, b?.column(0), name)?;
        }
        if offsets.is_empty() {
            offsets.push(0);
        }
        if should_shrink_flat(data.len(), data.capacity()) {
            data.shrink_to_fit();
        }
        Ok((offsets, data))
    }

    /// Visit an f64 column batch by batch: `f(first_row, values)`, with a NULL read as
    /// NaN exactly as [`TableFile::f64`] reads it. For a caller that folds the column into
    /// something smaller (a mask, a count) and never needs all of it at once: the
    /// resident set is one batch rather than 8 bytes a row.
    pub fn visit_f64(
        &self,
        name: &str,
        mut f: impl FnMut(usize, &[f64]) -> Result<()>,
    ) -> Result<()> {
        let mut buf: Vec<f64> = Vec::with_capacity(SCALAR_BATCH_ROWS);
        let mut first = 0usize;
        for b in self.column(name, SCALAR_BATCH_ROWS)? {
            buf.clear();
            push_f64(&mut buf, b?.column(0), name)?;
            f(first, &buf)?;
            first += buf.len();
        }
        Ok(())
    }

    /// The values of `rows` (strictly ascending rows of this handle) of an f64 column:
    /// exactly `self.f64(name)?` indexed at `rows`, decoded batch by batch so only the
    /// picked values are held. A row past the end is an error.
    pub fn f64_rows(&self, name: &str, rows: &[usize]) -> Result<Vec<f64>> {
        self.gather_rows(name, rows, |col, k, out: &mut Vec<f64>| {
            let a: &Float64Array = downcast(col, name, "f64")?;
            out.extend(
                k.iter()
                    .map(|&k| if a.is_null(k) { f64::NAN } else { a.value(k) }),
            );
            Ok(())
        })
    }

    /// [`TableFile::f64_rows`] for a required i32 column: `self.i32(name)?` at `rows`,
    /// and a NULL anywhere in the column is refused, naming its row, as `i32` refuses it.
    pub fn i32_rows(&self, name: &str, rows: &[usize]) -> Result<Vec<i32>> {
        self.gather_rows(name, rows, |col, k, out: &mut Vec<i32>| {
            let a: &Int32Array = downcast(col, name, "i32")?;
            out.extend(k.iter().map(|&k| a.value(k)));
            Ok(())
        })
    }

    /// [`TableFile::i32_rows`] for a u32 column.
    pub fn u32_rows(&self, name: &str, rows: &[usize]) -> Result<Vec<u32>> {
        self.gather_rows(name, rows, |col, k, out: &mut Vec<u32>| {
            let a: &UInt32Array = downcast(col, name, "u32")?;
            out.extend(k.iter().map(|&k| a.value(k)));
            Ok(())
        })
    }

    /// [`TableFile::i32_rows`] for a string column: `self.str(name)?` at `rows`, one
    /// `String` per picked row only.
    pub fn str_rows(&self, name: &str, rows: &[usize]) -> Result<Vec<String>> {
        self.gather_rows(name, rows, |col, k, out: &mut Vec<String>| {
            let a: &StringArray = downcast(col, name, "utf8")?;
            out.extend(k.iter().map(|&k| a.value(k).to_string()));
            Ok(())
        })
    }

    /// [`TableFile::str_rows`] in the layout of [`TableFile::str_flat`]: the picked values
    /// concatenated into one `String`, with `rows.len() + 1` byte offsets (value `j` is
    /// `data[offsets[j]..offsets[j + 1]]`). Two allocations for the picked rows instead of
    /// one per row, and nothing for the rows not picked. Same null policy as `str_rows`.
    pub fn str_flat_rows(&self, name: &str, rows: &[usize]) -> Result<(Vec<usize>, String)> {
        if rows.windows(2).any(|w| w[0] >= w[1]) {
            return Err(anyhow!(
                "{}: rows to read from column '{name}' must be strictly ascending",
                self.path
            ));
        }
        let data_hint = if rows.is_empty() || self.nrows == 0 {
            0
        } else {
            let whole = self.utf8_uncompressed_bytes_hint(name)?;
            let scaled = (whole as u128).saturating_mul(rows.len() as u128) / (self.nrows as u128);
            usize::try_from(scaled).unwrap_or(usize::MAX)
        };
        let mut data = String::with_capacity(data_hint);
        let mut offsets = Vec::with_capacity(rows.len() + 1);
        offsets.push(0);
        self.gather_rows(name, rows, |col, k, _out: &mut Vec<()>| {
            let a: &StringArray = downcast(col, name, "utf8")?;
            if !k.is_empty() {
                let batch_bytes: usize = k.iter().map(|&idx| a.value(idx).len()).sum();
                data.reserve(batch_bytes);
                for &idx in k {
                    data.push_str(a.value(idx));
                    offsets.push(data.len());
                }
            }
            Ok(())
        })?;
        if should_shrink_flat(data.len(), data.capacity()) {
            data.shrink_to_fit();
        }
        Ok((offsets, data))
    }

    /// Stream `name` and hand `pick` each batch with the batch-relative indices of the
    /// requested rows in it. The column's type is checked on every batch by `pick`, and a
    /// NULL in a column `pick` does not read as NaN is refused with its absolute row, on
    /// every batch, picked or not: the whole-column getters refuse it wherever it is.
    fn gather_rows<T>(
        &self,
        name: &str,
        rows: &[usize],
        mut pick: impl FnMut(&ArrayRef, &[usize], &mut Vec<T>) -> Result<()>,
    ) -> Result<Vec<T>> {
        if rows.windows(2).any(|w| w[0] >= w[1]) {
            return Err(anyhow!(
                "{}: rows to read from column '{name}' must be strictly ascending",
                self.path
            ));
        }
        let nullable_as_nan = matches!(
            self.schema.field(self.idx(name)?).data_type(),
            DataType::Float64
        );
        let mut out: Vec<T> = Vec::with_capacity(rows.len());
        let mut local: Vec<usize> = Vec::new();
        let mut first = 0usize;
        let mut next = 0usize;
        for b in self.column(name, SCALAR_BATCH_ROWS)? {
            let b = b?;
            let col = b.column(0);
            let len = col.len();
            local.clear();
            while next < rows.len() && rows[next] < first + len {
                local.push(rows[next] - first);
                next += 1;
            }
            // `pick` first, so a column of the wrong type is reported as such, as the
            // getters report it, before any NULL in it is.
            pick(col, &local, &mut out)?;
            if !nullable_as_nan && col.null_count() > 0 {
                let k = (0..len).find(|&k| col.is_null(k)).unwrap_or(0);
                return Err(reject_null(name, first + k));
            }
            first += len;
        }
        if next < rows.len() {
            return Err(anyhow!(
                "{}: row {} of column '{name}' is past the end ({} rows)",
                self.path,
                rows[next],
                first
            ));
        }
        Ok(out)
    }

    /// Read an f32 list column into one flat values buffer plus `nrows + 1` offsets
    /// (row `r` is `values[offsets[r]..offsets[r + 1]]`): one allocation for the whole
    /// column instead of one per row, which is what makes a chromatogram table with tens
    /// of millions of short traces affordable to hold.
    pub fn list_f32_flat(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let mut offsets = Vec::with_capacity(self.nrows + 1);
        let mut values = Vec::with_capacity(self.list_f32_values_hint(name)?);
        for b in self.column(name, LIST_BATCH_ROWS)? {
            push_list_f32_flat(&mut offsets, &mut values, b?.column(0), name)?;
        }
        if offsets.is_empty() {
            offsets.push(0);
        }
        let elem = std::mem::size_of::<f32>();
        if should_shrink_flat(
            values.len().saturating_mul(elem),
            values.capacity().saturating_mul(elem),
        ) {
            values.shrink_to_fit();
        }
        Ok((offsets, values))
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod projection_tests;

#[cfg(test)]
mod write_chunking_tests;

#[cfg(test)]
mod batch_writer_tests;

/// The digest a hashed writer returns is the blake3 of the published file, for every writer
/// type and shape, and hashing does not change a byte of the file.
#[cfg(test)]
mod hash_on_write_tests;

#[cfg(test)]
mod streaming_tests;

/// The float columns are written without a dictionary and everything else keeps one, the
/// per-row decoders agree on both sides of their null fast path, and [`ListF32`] returns
/// exactly what the per-row `ArrayRef` path returned.
#[cfg(test)]
mod encoding_tests;

#[cfg(test)]
mod selection_tests;

/// Microbenchmarks for the writer properties and the list view. Ignored by default; run
/// them with
///
/// ```text
/// cargo test -p mumdia-io --release -- --ignored --nocapture bench_
/// ```
///
/// Both arms of every A/B build their inputs the same way OUTSIDE the timer and the timer
/// covers only the operation being compared.
#[cfg(test)]
mod writer_bench;
