//! The chromatogram table's two on-disk layouts, and the encoder and decoder between them
//! (docs/15_data_dictionary.md, `chromatograms.parquet`).
//!
//! Both layouts hold the same rows in the same order: one per predicted fragment of an
//! accepted candidate, then, in window-grid mode, the candidate's three MS1 isotope XICs.
//! Candidates are ascending and each candidate's rows are contiguous. The layouts differ
//! only in how a row's two traces are stored.
//!
//! **v1** (`extract.chromatogram_schema = 1`, the default before 2026-09-27) stores each
//! trace whole. `rt` is the row's retention-time axis and `intensity` its values on that
//! axis, the same length, and both are empty for a predicted fragment that was never
//! observed. In window-grid mode every observed row of a candidate repeats the same axis,
//! and a fragment's trace is zero over most of the candidate's RT window. On the AIF run of
//! docs/15 ("Layout v2"), the `rt` column held 10.8 times the values that one axis per
//! candidate needs, and 57% of the `intensity` values lay outside their trace's nonzero run.
//!
//! **v2** (`extract.chromatogram_schema = 2`, the default) stores the two traces in two
//! list columns of other names, `rt_axis` and `intensity_trimmed`, and adds two `u32`
//! columns:
//!
//! * `trace_len` is the length of the row's full trace, and 0 for a fragment that was never
//!   observed. `trace_offset` is the position, in that full trace, of the first stored
//!   intensity.
//! * `intensity_trimmed` holds the full trace from its first to its last value that is not
//!   `+0.0`. The comparison is on the bit pattern, so a `-0.0` or a NaN is stored as it is.
//!   Every value outside the stored run is `+0.0`, and a trace that is `+0.0` throughout
//!   stores no value at all (`trace_len` still says how long it is).
//! * `rt_axis` holds the row's axis only where a reader cannot know it already. A row with
//!   a non-empty trace writes its axis, unless the last row that wrote an axis in the same
//!   parquet row group belongs to the same candidate and wrote a bit-identical axis. Then
//!   the row writes an empty `rt_axis`, and its axis is that one. In window-grid mode this
//!   is one axis per candidate per row group. In sparse mode
//!   (`extract.emit_window_grid = false`) each fragment has an axis of its own, so nearly
//!   every row writes one.
//!
//! The list columns are renamed rather than reused so that a reader that knows only v1
//! fails on a v2 table instead of misreading it. An older engine binary, or a script that
//! reads `rt` and `intensity`, stops at the missing column; with the v1 names kept it would
//! take an empty `rt` beside a trimmed trace as an observed row, and compute from it
//! without an error.
//!
//! The rule restarts at every row group, so **each row group can be read on its own**. That
//! is what makes the layout safe at the seams the readers cut. Quant reads the table row
//! group by row group, the pool splices whole row groups, and the features main pass starts
//! every chunk at a candidate's first row.
//!
//! [`Decoder::row`] turns every v2 row back into its v1 row: the same axis values and the
//! same full trace, bit for bit. Every stage downstream of extract builds its in-memory
//! store from those rows, so it writes the same bytes from either layout.
//!
//! **Ion mobility** (4D data, docs/35_diapasef.md). A table of a run whose spectra carry
//! a per-peak 1/K0, written while a consumer of the list is on, has one more list column: each row's per-point 1/K0, `+0.0` where the
//! trace has no peak. In v1 it is `im`, parallel to `intensity` (schema v3); in v2 it is
//! `im_trimmed`, cut to the run `intensity_trimmed` keeps, with the same `trace_offset` and
//! the same length (schema v4), and [`Decoder::row_im`] rebuilds it with `+0.0` margins as
//! it rebuilds the trace. A 3D run writes neither, so its table is the v1 or v2 table it
//! always was. The mobility of a point outside the stored run is `+0.0` in both layouts,
//! because extract writes `+0.0` wherever the trace is `+0.0` there.

use anyhow::{anyhow, bail, Context, Result};
use arrow::array::{Array, ArrayRef, Float32Array, Float64Array, StringArray, UInt32Array};
use arrow::record_batch::RecordBatch;
use mumdia_io::table::{Col, ListF32, TableFile, TableWriter};

/// The v1 list column holding a row's retention-time axis.
pub const RT: &str = "rt";
/// The v1 list column holding a row's full intensity trace.
pub const INTENSITY: &str = "intensity";
/// The v2 list column holding a row's retention-time axis, where no earlier row of its
/// candidate in the row group supplies it (module docs).
pub const RT_AXIS: &str = "rt_axis";
/// The v2 list column holding a row's trace from its first to its last value that is not
/// `+0.0`.
pub const INTENSITY_TRIMMED: &str = "intensity_trimmed";
/// The v2 column holding where a row's stored intensities start in its full trace.
pub const TRACE_OFFSET: &str = "trace_offset";
/// The v2 column holding the length of a row's full trace (0: never observed).
pub const TRACE_LEN: &str = "trace_len";
/// The v1 list column holding a row's per-point 1/K0 on 4D data (schema v3).
pub const IM: &str = "im";
/// The v2 list column holding a row's per-point 1/K0 on 4D data, cut like
/// `intensity_trimmed` (schema v4).
pub const IM_TRIMMED: &str = "im_trimmed";
/// The per-row Q1 decision of a table with cycle traces (`extract.q1_traces`, v5 and v6).
pub const Q1_CLASS: &str = "q1_class";

/// Rows per parquet row group of a chromatogram table written by extract: about 64k rows of
/// two ~60-point traces, ~30 MB uncompressed in v1, which bounds the encoder's in-progress
/// buffer. The v2 axis rule restarts at these boundaries, so the writer and
/// [`Encoder`] must agree on it; both take it from here.
pub const ROW_GROUP_ROWS: usize = 1 << 16;

/// Row groups a chromatogram writer of a 4D run encodes at once
/// (`TableWriter::with_row_groups_in_flight`), each as one codec-pool job while the next
/// fills. An upper bound: the codec pool caps it at its own thread count, and without a
/// pool (`--threads 1`, `MUMDIA_PARQUET_THREADS` 0 or 1) the row groups are encoded as
/// they always were. Each group in flight holds its rows, tens of MB, until it is encoded.
/// The one constant for every chromatogram writer that uses it. This is the legacy fixed
/// upper bound; new callers should prefer [`row_groups_in_flight_for_bytes`].
pub const ROW_GROUPS_IN_FLIGHT: usize = 16;

/// Hard cap on per-writer row groups in flight returned by [`row_groups_in_flight_for_budget`]
/// and [`row_groups_in_flight_for_bytes`], matching the default 8-thread codec pool cap.
pub const WRITER_IN_FLIGHT_MAX_GROUPS: usize = 8;

/// Default total uncompressed writer residency target across concurrent chains (512 MiB),
/// divided by `chains_in_flight` in [`row_groups_in_flight_for_bytes`].
pub const WRITER_IN_FLIGHT_TARGET_BYTES: usize = 512 << 20;

/// Fallback per-row-group uncompressed size (32 MiB) when a caller passes `0` to
/// [`row_groups_in_flight_for_budget`], matching `extract::writer_flight_bytes`.
pub const DEFAULT_ROW_GROUP_EST_BYTES: usize = 32 << 20;

/// Conservative fixed per-row Arrow byte budget for `frag_name` (4 B i32 offset + ~8 B UTF-8,
/// covering `ms1_mono` / `y10+` without under-estimating).
const EST_FRAG_NAME_BYTES_PER_ROW: usize = 12;

/// Estimate the uncompressed Arrow memory size (bytes) of one chromatogram row group of
/// `row_group_rows` rows carrying `avg_rt_floats_per_row` stored `rt`/`rt_axis` floats and
/// `avg_trace_floats_per_row` stored intensity floats (and the same for `im`/`im_trimmed` when
/// `opt.im` is true). Pure saturating integer math; safe for arbitrary inputs.
pub fn estimate_row_group_bytes(
    row_group_rows: usize,
    avg_rt_floats_per_row: usize,
    avg_trace_floats_per_row: usize,
    layout: Layout,
    opt: Optional,
) -> usize {
    // Scalars: candidate_id (u32) + frag_name (i32 offset + ~8 B) + predicted_intensity (f32).
    let mut fixed =
        std::mem::size_of::<u32>() + EST_FRAG_NAME_BYTES_PER_ROW + std::mem::size_of::<f32>();
    if opt.frag_mz {
        fixed += std::mem::size_of::<f64>();
    }
    if opt.frag_obs_mz {
        fixed += std::mem::size_of::<f64>();
    }
    // LargeList i64 offset buffers: rt + intensity (+ im).
    fixed += 2 * std::mem::size_of::<i64>();
    if layout == Layout::V2 {
        fixed += 2 * std::mem::size_of::<u32>(); // trace_offset + trace_len
    }
    if opt.im {
        fixed += std::mem::size_of::<i64>();
    }
    if opt.q1_class {
        fixed += std::mem::size_of::<f32>();
    }
    let trace_lists = 1usize + usize::from(opt.im);
    let var_floats =
        avg_rt_floats_per_row.saturating_add(avg_trace_floats_per_row.saturating_mul(trace_lists));
    let per_row = fixed.saturating_add(var_floats.saturating_mul(std::mem::size_of::<f32>()));
    row_group_rows.saturating_mul(per_row)
}

/// Byte-budgeted row groups in flight for one chromatogram writer under an explicit total
/// uncompressed residency target `target_bytes` shared across `chains_in_flight`.
///
/// Always clamped to `1..=codec_threads.clamp(1, WRITER_IN_FLIGHT_MAX_GROUPS)`. Passing
/// `est_row_group_bytes == 0` falls back to [`DEFAULT_ROW_GROUP_EST_BYTES`]. Does not alter
/// Parquet bytes because `ColumnEncoder` appends finished row groups in strict submission
/// order (`mumdia-io/src/codec.rs`).
pub fn row_groups_in_flight_for_budget(
    est_row_group_bytes: usize,
    target_bytes: usize,
    codec_threads: usize,
    chains_in_flight: usize,
) -> usize {
    let max_groups = codec_threads.clamp(1, WRITER_IN_FLIGHT_MAX_GROUPS);
    let per_chain_budget = target_bytes / chains_in_flight.max(1);
    let rg_bytes = if est_row_group_bytes == 0 {
        DEFAULT_ROW_GROUP_EST_BYTES
    } else {
        est_row_group_bytes
    };
    (per_chain_budget / rg_bytes).clamp(1, max_groups)
}

/// [`row_groups_in_flight_for_budget`] using [`WRITER_IN_FLIGHT_TARGET_BYTES`] (512 MiB).
pub fn row_groups_in_flight_for_bytes(
    est_row_group_bytes: usize,
    codec_threads: usize,
    chains_in_flight: usize,
) -> usize {
    row_groups_in_flight_for_budget(
        est_row_group_bytes,
        WRITER_IN_FLIGHT_TARGET_BYTES,
        codec_threads,
        chains_in_flight,
    )
}

/// Test knob: rows per chromatogram row group, instead of [`ROW_GROUP_ROWS`]. It moves the
/// row-group seams of the chromatogram table and nothing else, so every downstream table
/// must come out byte-identical whatever it is set to. `ci/smoke.sh` sets it to 1 to put a
/// seam at every row of a v2 table. Unset, empty, 0 or unparsable means the default.
pub const ROW_GROUP_ROWS_ENV: &str = "MUMDIA_CHROM_ROW_GROUP_ROWS";

/// The rows per row group extract writes: [`ROW_GROUP_ROWS`], or [`ROW_GROUP_ROWS_ENV`].
pub fn row_group_rows() -> usize {
    // The literal rather than `ROW_GROUP_ROWS_ENV`, so the generated configuration
    // reference (docs/24) lists the variable by name.
    std::env::var("MUMDIA_CHROM_ROW_GROUP_ROWS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(ROW_GROUP_ROWS)
}

/// Which of the two layouts a chromatogram table has (module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    V1,
    V2,
}

impl Layout {
    /// The layout `extract.chromatogram_schema` names.
    pub fn from_schema_version(version: u32) -> Result<Layout> {
        match version {
            1 => Ok(Layout::V1),
            2 => Ok(Layout::V2),
            v => bail!("chromatogram schema {v} does not exist; use 1 or 2"),
        }
    }

    /// The schema version recorded for a table in this layout.
    pub fn version(self) -> u32 {
        match self {
            Layout::V1 => 1,
            Layout::V2 => 2,
        }
    }

    /// The layout of an open table, from its columns: v2 carries all four of its trace
    /// columns and neither v1 list column, v1 none of the four. Anything in between is an
    /// error rather than a guess. A v1 table missing `rt` or `intensity` is V1 here and
    /// fails at the projection, with the missing column named, as it always has.
    pub fn of(tf: &TableFile) -> Result<Layout> {
        let v2: Vec<&str> = Layout::V2
            .trace_columns()
            .iter()
            .copied()
            .filter(|c| tf.has_column(c))
            .collect();
        let v1: Vec<&str> = [RT, INTENSITY]
            .into_iter()
            .filter(|c| tf.has_column(c))
            .collect();
        match v2.len() {
            0 => Ok(Layout::V1),
            4 if v1.is_empty() => Ok(Layout::V2),
            _ => bail!(
                "{} has the chromatogram v2 columns {v2:?} of {:?} and the v1 columns \
                 {v1:?}; a v2 table carries all four v2 columns and neither v1 list column, \
                 so it is neither layout",
                tf.path(),
                Layout::V2.trace_columns()
            ),
        }
    }

    /// The list column holding a row's retention-time axis.
    pub fn rt_column(self) -> &'static str {
        match self {
            Layout::V1 => RT,
            Layout::V2 => RT_AXIS,
        }
    }

    /// The list column holding a row's intensities.
    pub fn intensity_column(self) -> &'static str {
        match self {
            Layout::V1 => INTENSITY,
            Layout::V2 => INTENSITY_TRIMMED,
        }
    }

    /// The list column holding a row's per-point 1/K0, on a 4D table.
    pub fn im_column(self) -> &'static str {
        match self {
            Layout::V1 => IM,
            Layout::V2 => IM_TRIMMED,
        }
    }

    /// Every column that holds a row's traces, which a reader projects beside
    /// `candidate_id` and the per-fragment columns: the two list columns, then in v2 the
    /// two trace columns.
    pub fn trace_columns(self) -> &'static [&'static str] {
        match self {
            Layout::V1 => &[RT, INTENSITY],
            Layout::V2 => &[RT_AXIS, INTENSITY_TRIMMED, TRACE_OFFSET, TRACE_LEN],
        }
    }
}

/// The two trace columns of one decoded batch of a v2 table.
pub struct TraceCols<'a> {
    offset: &'a UInt32Array,
    len: &'a UInt32Array,
}

impl<'a> TraceCols<'a> {
    /// The trace columns of `b`, by name. Both must be `u32` without nulls: a null slot
    /// would be read as whatever value lies behind the validity bitmap.
    pub fn of(b: &'a RecordBatch) -> Result<TraceCols<'a>> {
        let col = |name: &str| -> Result<&'a UInt32Array> {
            let i = b
                .schema()
                .index_of(name)
                .map_err(|_| anyhow!("chromatogram v2 batch has no column '{name}'"))?;
            let a = b
                .column(i)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| anyhow!("chromatogram column '{name}' is not u32"))?;
            if a.null_count() > 0 {
                bail!("chromatogram column '{name}' holds a null");
            }
            Ok(a)
        };
        Ok(TraceCols {
            offset: col(TRACE_OFFSET)?,
            len: col(TRACE_LEN)?,
        })
    }

    #[inline]
    pub fn offset(&self, k: usize) -> u32 {
        self.offset.value(k)
    }

    #[inline]
    pub fn len(&self, k: usize) -> u32 {
        self.len.value(k)
    }
}

/// Whether two axes are the same bit patterns. `==` would call `-0.0` and `0.0` equal and a
/// NaN unequal to itself; the v2 reader hands back the stored bits, so the writer may only
/// drop an axis that is bit-identical to the one it refers to.
fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The run `lo..hi` of `v` from its first to its last value that is not `+0.0`, by bit
/// pattern; `(0, 0)` when there is none.
pub(crate) fn stored_run(v: &[f32]) -> (usize, usize) {
    match v.iter().position(|x| x.to_bits() != 0) {
        None => (0, 0),
        Some(lo) => {
            let hi = v.iter().rposition(|x| x.to_bits() != 0).map_or(lo, |i| i) + 1;
            (lo, hi)
        }
    }
}

/// One row as the v2 layout stores it.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodedRow {
    pub rt: Vec<f32>,
    pub intensity: Vec<f32>,
    pub trace_offset: u32,
    pub trace_len: u32,
    /// The row's per-point 1/K0 cut like `intensity` (`im_trimmed`); empty on 3D data.
    pub im: Vec<f32>,
}

/// Encodes a table's rows, in table order, into the v2 layout. It counts the rows it is
/// given, so it knows where each row group starts; every row of the table must pass
/// through it exactly once, in the order it is written, and the writer must cut row groups
/// every `row_group_rows` rows (what [`TableWriter::with_row_group_rows`] does).
pub struct Encoder {
    row_group_rows: u64,
    row: u64,
    /// The candidate whose axis was the last one written in this row group, and that axis.
    open: Option<u32>,
    /// Opaque caller-supplied identity of the immutable axis currently stored in `self.axis`,
    /// valid only together with `self.open == Some(cid)`. Cleared on every row-group reset
    /// and whenever an untokenized call overwrites `self.axis`.
    open_token: Option<u64>,
    axis: Vec<f32>,
}

impl Encoder {
    pub fn new(row_group_rows: usize) -> Encoder {
        Encoder {
            row_group_rows: row_group_rows.max(1) as u64,
            row: 0,
            open: None,
            open_token: None,
            axis: Vec::new(),
        }
    }

    /// Resolve v2 `rt_axis` deduplication and the row-group counter for a row whose full
    /// trace length is `trace_len` (`0` => unobserved). Returns `Ok(true)` iff the caller
    /// must emit `rt` into the row's `rt_axis` column.
    ///
    /// All validation runs before mutating `row`, `open`, `open_token`, or `axis`, so `Err`
    /// leaves the encoder unchanged.
    fn resolve_axis(
        &mut self,
        cid: u32,
        rt: &[f32],
        trace_len: u32,
        axis_token: Option<u64>,
    ) -> Result<bool> {
        let n = trace_len as usize;
        if rt.len() != n {
            bail!(
                "chromatogram row for candidate_id {cid} has {} retention-time points but {} \
                 intensity points; the v2 layout stores one trace length for both",
                rt.len(),
                trace_len
            );
        }
        if self.row.is_multiple_of(self.row_group_rows) {
            // A new row group: nothing written before it may be referred to.
            self.open = None;
            self.open_token = None;
        }
        self.row += 1;
        if n == 0 {
            return Ok(false);
        }
        if self.open == Some(cid) {
            if axis_token.is_some() && self.open_token == axis_token && self.axis.len() == n {
                return Ok(false);
            }
            if same_bits(&self.axis, rt) {
                if axis_token.is_some() {
                    self.open_token = axis_token;
                }
                return Ok(false);
            }
        }
        self.open = Some(cid);
        self.open_token = axis_token;
        self.axis.clear();
        self.axis.extend_from_slice(rt);
        Ok(true)
    }

    /// Encode the next row: candidate `cid`, with its v1 axis and trace.
    pub fn encode(&mut self, cid: u32, rt: Vec<f32>, intensity: Vec<f32>) -> Result<EncodedRow> {
        self.encode_im(cid, rt, intensity, None)
    }

    /// [`Encoder::encode`] with the row's per-point 1/K0 (4D data), which is cut to the run
    /// the trace keeps. It must be as long as the trace. Validation runs before any encoder
    /// state is mutated.
    pub fn encode_im(
        &mut self,
        cid: u32,
        rt: Vec<f32>,
        intensity: Vec<f32>,
        im: Option<Vec<f32>>,
    ) -> Result<EncodedRow> {
        if let Some(im) = &im {
            if im.len() != intensity.len() {
                bail!(
                    "chromatogram row for candidate_id {cid} has {} mobility values for {} \
                     intensity points",
                    im.len(),
                    intensity.len()
                );
            }
        }
        if rt.len() != intensity.len() {
            bail!(
                "chromatogram row for candidate_id {cid} has {} retention-time points but {} \
                 intensity points; the v2 layout stores one trace length for both",
                rt.len(),
                intensity.len()
            );
        }
        let n = rt.len();
        let trace_len = u32::try_from(n).map_err(|_| {
            anyhow!("chromatogram row for candidate_id {cid} has {n} points, above u32")
        })?;
        let emit_rt = self.resolve_axis(cid, &rt, trace_len, None)?;
        if n == 0 {
            return Ok(EncodedRow {
                rt,
                intensity,
                trace_offset: 0,
                trace_len: 0,
                im: Vec::new(),
            });
        }
        let rt = if emit_rt { rt } else { Vec::new() };
        let (lo, hi) = stored_run(&intensity);
        let intensity = if lo == 0 && hi == n {
            intensity
        } else {
            intensity[lo..hi].to_vec()
        };
        let im = match im {
            Some(im) if lo == 0 && hi == n => im,
            Some(im) => im[lo..hi].to_vec(),
            None => Vec::new(),
        };
        Ok(EncodedRow {
            rt,
            intensity,
            // `lo < n`, which fits: `n` did.
            trace_offset: lo as u32,
            trace_len,
            im,
        })
    }

    /// Resolve only the v2 `rt_axis` deduplication and row-group counter for a pre-trimmed
    /// row whose full trace length is `trace_len` (0 => unobserved). Returns the `rt_axis`
    /// slice to write (empty when omitted or unobserved). Exact bit-for-bit match with
    /// `encode_im`.
    pub fn encode_pretrimmed_axis(
        &mut self,
        cid: u32,
        rt: &[f32],
        trace_len: u32,
    ) -> Result<Vec<f32>> {
        let emit = self.resolve_axis(cid, rt, trace_len, None)?;
        Ok(if emit { rt.to_vec() } else { Vec::new() })
    }

    /// Like [`Encoder::encode_pretrimmed_axis`], bypassing `same_bits` in O(1) when `(cid,
    /// axis_token)` matches the axis already open in the current row group.
    ///
    /// # `axis_token` contract
    /// Within one `Encoder` stream, a given `(cid, axis_token)` must identify an immutable
    /// axis bit pattern; callers must never reuse a token across distinct `rt` slices for
    /// the same `cid`. In particular, when `extract.retain_top_peaks > 1` emits multiple
    /// `CandOut` records sharing the same `cid` with different `chrom_axis` buffers, callers
    /// must pass a monotonic per-`CandOut` counter (e.g. `state.n_accepted`), never a
    /// constant or a freed/reused heap pointer address.
    pub fn encode_shared_grid_axis(
        &mut self,
        cid: u32,
        rt: &[f32],
        trace_len: u32,
        axis_token: u64,
    ) -> Result<Vec<f32>> {
        let emit = self.resolve_axis(cid, rt, trace_len, Some(axis_token))?;
        Ok(if emit { rt.to_vec() } else { Vec::new() })
    }

    /// Zero-allocation counterpart to [`Encoder::encode_shared_grid_axis`], returning
    /// `Ok(true)` iff the caller must append `rt` to its flat `rt_axis` buffer. See
    /// [`Encoder::encode_shared_grid_axis`] for the `axis_token` contract.
    pub fn encode_shared_grid_axis_emit(
        &mut self,
        cid: u32,
        rt: &[f32],
        trace_len: u32,
        axis_token: u64,
    ) -> Result<bool> {
        self.resolve_axis(cid, rt, trace_len, Some(axis_token))
    }

    /// Append the v2 `rt_axis` entry directly into CSR `(rt_offsets, rt_values)` buffers
    /// without allocating. Validation runs before mutating either the encoder or the output
    /// buffers. See [`Encoder::encode_shared_grid_axis`] for the `axis_token` contract.
    pub fn encode_shared_grid_axis_into(
        &mut self,
        cid: u32,
        rt: &[f32],
        trace_len: u32,
        axis_token: u64,
        rt_offsets: &mut Vec<i64>,
        rt_values: &mut Vec<f32>,
    ) -> Result<()> {
        let emit = self.resolve_axis(cid, rt, trace_len, Some(axis_token))?;
        if emit {
            push_flat_slice(rt_offsets, rt_values, rt);
        } else {
            push_flat_empty(rt_offsets, rt_values);
        }
        Ok(())
    }

    /// Encode the next v2 row directly into flat CSR buffers in `rows` with zero per-row
    /// `Vec<f32>` allocations. Validation runs before mutating either `self` or `rows`.
    pub fn encode_into(
        &mut self,
        rows: &mut FlatRows,
        cid: u32,
        rt: &[f32],
        intensity: &[f32],
        im: Option<&[f32]>,
    ) -> Result<()> {
        self.encode_into_with_token(rows, cid, rt, intensity, im, None)
    }

    /// Like [`Encoder::encode_into`], with a caller-supplied `axis_token` that bypasses
    /// `same_bits` in O(1) when `(cid, axis_token)` matches the open axis of the current row
    /// group. See [`Encoder::encode_shared_grid_axis`] for the `axis_token` contract.
    pub fn encode_same_axis_into(
        &mut self,
        rows: &mut FlatRows,
        cid: u32,
        rt: &[f32],
        intensity: &[f32],
        im: Option<&[f32]>,
        axis_token: u64,
    ) -> Result<()> {
        self.encode_into_with_token(rows, cid, rt, intensity, im, Some(axis_token))
    }

    fn encode_into_with_token(
        &mut self,
        rows: &mut FlatRows,
        cid: u32,
        rt: &[f32],
        intensity: &[f32],
        im: Option<&[f32]>,
        axis_token: Option<u64>,
    ) -> Result<()> {
        if let Some(im_slice) = im {
            if im_slice.len() != intensity.len() {
                bail!(
                    "chromatogram row for candidate_id {cid} has {} mobility values for {} \
                     intensity points",
                    im_slice.len(),
                    intensity.len()
                );
            }
        }
        if rt.len() != intensity.len() {
            bail!(
                "chromatogram row for candidate_id {cid} has {} retention-time points but {} \
                 intensity points; the v2 layout stores one trace length for both",
                rt.len(),
                intensity.len()
            );
        }
        let n = rt.len();
        let trace_len = u32::try_from(n).map_err(|_| {
            anyhow!("chromatogram row for candidate_id {cid} has {n} points, above u32")
        })?;
        // Use `rt_offsets` rather than `cid.len()` so callers may push scalar metadata either
        // before or after `encode_into`.
        let prior_rows = rows.rt_offsets.len().saturating_sub(1);
        let im_rows = rows.im_offsets.len().saturating_sub(1);
        if im.is_some() && prior_rows > 0 && im_rows != prior_rows {
            bail!(
                "chromatogram flat rows received mobility values for row {prior_rows} of \
                 candidate_id {cid} without mobility on earlier rows"
            );
        }
        if im.is_none() && im_rows > 0 {
            bail!(
                "chromatogram flat rows omitted mobility values for row {prior_rows} of \
                 candidate_id {cid} after mobility on earlier rows"
            );
        }
        let emit_rt = self.resolve_axis(cid, rt, trace_len, axis_token)?;
        if n == 0 {
            push_flat_empty(&mut rows.rt_offsets, &rows.rt_values);
            push_flat_empty(&mut rows.int_offsets, &rows.int_values);
            rows.trace_offset.push(0);
            rows.trace_len.push(0);
            if im.is_some() {
                push_flat_empty(&mut rows.im_offsets, &rows.im_values);
            }
            return Ok(());
        }
        if emit_rt {
            push_flat_slice(&mut rows.rt_offsets, &mut rows.rt_values, rt);
        } else {
            push_flat_empty(&mut rows.rt_offsets, &rows.rt_values);
        }
        let (lo, hi) = stored_run(intensity);
        push_flat_slice(
            &mut rows.int_offsets,
            &mut rows.int_values,
            &intensity[lo..hi],
        );
        // `lo < n` (or `0`), which fits: `n` did.
        rows.trace_offset.push(lo as u32);
        rows.trace_len.push(trace_len);
        if let Some(im_slice) = im {
            push_flat_slice(&mut rows.im_offsets, &mut rows.im_values, &im_slice[lo..hi]);
        }
        Ok(())
    }
}

/// Decodes the rows of a v2 table, in table order, back into their v1 form. One decoder per
/// read scope: it must see every row of the scope in order, from the start of a row group
/// or from a candidate's first row (module docs).
#[derive(Default)]
pub struct Decoder {
    /// The candidate of the last row that carried an axis in this scope, and that axis.
    open: Option<u32>,
    axis: Vec<f32>,
    /// The last trace rebuilt with its zero margins.
    dense: Vec<f32>,
    /// The last per-point 1/K0 rebuilt with its zero margins.
    dense_im: Vec<f32>,
}

impl Decoder {
    pub fn new() -> Decoder {
        Decoder::default()
    }

    /// Check one stored row and take its axis when it carries one.
    fn resolve(
        &mut self,
        cid: u32,
        rt: &[f32],
        intensity: &[f32],
        trace_offset: u32,
        trace_len: u32,
    ) -> Result<()> {
        let n = trace_len as usize;
        if n == 0 {
            if !rt.is_empty() || !intensity.is_empty() || trace_offset != 0 {
                bail!(
                    "chromatogram row for candidate_id {cid} has trace_len 0 (a fragment \
                     that was never observed) but {} retention-time and {} intensity values \
                     at offset {trace_offset}",
                    rt.len(),
                    intensity.len()
                );
            }
            return Ok(());
        }
        if !rt.is_empty() {
            if rt.len() != n {
                bail!(
                    "chromatogram row for candidate_id {cid} has {} retention-time points \
                     but a trace_len of {n}",
                    rt.len()
                );
            }
            self.open = Some(cid);
            self.axis.clear();
            self.axis.extend_from_slice(rt);
        } else if self.open != Some(cid) {
            bail!(
                "chromatogram row for candidate_id {cid} has a {n}-point trace but no \
                 retention-time axis, and no earlier row of the candidate in this read \
                 carried one; a v2 table must be read from the start of a row group or from \
                 a candidate's first row"
            );
        } else if self.axis.len() != n {
            bail!(
                "chromatogram row for candidate_id {cid} has a trace_len of {n} but the \
                 candidate's retention-time axis has {} points",
                self.axis.len()
            );
        }
        if (trace_offset as usize)
            .checked_add(intensity.len())
            .is_none_or(|end| end > n)
        {
            bail!(
                "chromatogram row for candidate_id {cid} stores {} intensity values at \
                 offset {trace_offset} of a {n}-point trace",
                intensity.len()
            );
        }
        Ok(())
    }

    /// The v1 form of one stored row: its axis and its full trace, the same values bit for
    /// bit as the v1 layout stores. Both slices borrow from the row or from the decoder, so
    /// they are valid until the next call.
    pub fn row<'a>(
        &'a mut self,
        cid: u32,
        rt: &'a [f32],
        intensity: &'a [f32],
        trace_offset: u32,
        trace_len: u32,
    ) -> Result<(&'a [f32], &'a [f32])> {
        self.resolve(cid, rt, intensity, trace_offset, trace_len)?;
        let n = trace_len as usize;
        if n == 0 {
            return Ok((&[], &[]));
        }
        let Decoder { axis, dense, .. } = self;
        let axis: &'a Vec<f32> = axis;
        let rt: &'a [f32] = if rt.is_empty() { axis } else { rt };
        let o = trace_offset as usize;
        if o == 0 && intensity.len() == n {
            return Ok((rt, intensity));
        }
        dense.clear();
        dense.resize(n, 0.0);
        dense[o..o + intensity.len()].copy_from_slice(intensity);
        Ok((rt, dense))
    }

    /// [`Decoder::row`] with the row's stored per-point 1/K0 (`im_trimmed`), rebuilt to
    /// the full trace with `+0.0` outside the stored run. The mobility list must be as long
    /// as the stored intensities.
    pub fn row_im<'a>(
        &'a mut self,
        cid: u32,
        rt: &'a [f32],
        intensity: &'a [f32],
        im: &'a [f32],
        trace_offset: u32,
        trace_len: u32,
    ) -> Result<(&'a [f32], &'a [f32], &'a [f32])> {
        if im.len() != intensity.len() {
            bail!(
                "chromatogram row for candidate_id {cid} stores {} mobility values beside {} \
                 intensity values",
                im.len(),
                intensity.len()
            );
        }
        self.resolve(cid, rt, intensity, trace_offset, trace_len)?;
        let n = trace_len as usize;
        if n == 0 {
            return Ok((&[], &[], &[]));
        }
        let Decoder {
            axis,
            dense,
            dense_im,
            ..
        } = self;
        let axis: &'a Vec<f32> = axis;
        let rt: &'a [f32] = if rt.is_empty() { axis } else { rt };
        let o = trace_offset as usize;
        if o == 0 && intensity.len() == n {
            return Ok((rt, intensity, im));
        }
        dense.clear();
        dense.resize(n, 0.0);
        dense[o..o + intensity.len()].copy_from_slice(intensity);
        dense_im.clear();
        dense_im.resize(n, 0.0);
        dense_im[o..o + im.len()].copy_from_slice(im);
        Ok((rt, dense, dense_im))
    }

    /// [`Decoder::row`] without the trace: the checks and the row's axis (empty for an
    /// unobserved fragment). The caller rebuilds the trace into its own buffer with
    /// [`append_dense`], which is the trace `row` returns, without the decoder's copy.
    pub fn axis<'a>(
        &'a mut self,
        cid: u32,
        rt: &'a [f32],
        intensity: &[f32],
        trace_offset: u32,
        trace_len: u32,
    ) -> Result<&'a [f32]> {
        self.resolve(cid, rt, intensity, trace_offset, trace_len)?;
        if trace_len == 0 {
            return Ok(&[]);
        }
        Ok(if rt.is_empty() { &self.axis } else { rt })
    }

    /// Check one stored row and follow its axis, without rebuilding its trace: for a row
    /// the caller does not keep.
    pub fn skip(
        &mut self,
        cid: u32,
        rt: &[f32],
        intensity: &[f32],
        trace_offset: u32,
        trace_len: u32,
    ) -> Result<()> {
        self.resolve(cid, rt, intensity, trace_offset, trace_len)
    }
}

/// Append the v1 form of a stored run, `trace_len` values with `stored` at `trace_offset`
/// and `+0.0` around it, to `out`: the values [`Decoder::row`] and [`Decoder::row_im`]
/// rebuild, written where the caller keeps them. The run must lie inside the trace, which
/// [`Decoder::axis`] checks.
pub fn append_dense(stored: &[f32], trace_offset: u32, trace_len: u32, out: &mut Vec<f32>) {
    let start = out.len();
    out.resize(start + trace_offset as usize, 0.0);
    out.extend_from_slice(stored);
    out.resize(start + trace_len as usize, 0.0);
}

/// Which of the columns no reader requires a chromatogram table has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Optional {
    pub frag_mz: bool,
    pub frag_obs_mz: bool,
    /// The per-point 1/K0 list of a 4D table (`im` in v1, `im_trimmed` in v2).
    pub im: bool,
    /// The per-row Q1 decision of a table with cycle traces ([`Q1_CLASS`], v5 and v6).
    pub q1_class: bool,
}

impl Optional {
    /// Every column of a 3D table: what extract writes on 3D data.
    pub const ALL: Optional = Optional {
        frag_mz: true,
        frag_obs_mz: true,
        im: false,
        q1_class: false,
    };

    pub fn of(tf: &TableFile) -> Optional {
        Optional {
            frag_mz: tf.has_column("frag_mz"),
            frag_obs_mz: tf.has_column("frag_obs_mz"),
            im: tf.has_column(IM) || tf.has_column(IM_TRIMMED),
            q1_class: tf.has_column(Q1_CLASS),
        }
    }
}

/// The report parameter that says how far, in seconds, a table's traces reach beyond each
/// candidate's RT window (`extract::TracePad`). Absent, every trace lies inside its window.
pub const TRACE_PAD_PARAM: &str = "trace_pad_s";

/// The trace pad the chromatogram table at `path` records in its report
/// ([`TRACE_PAD_PARAM`]): 0 for a table without one, or without a readable report.
pub fn recorded_trace_pad(path: &str) -> f64 {
    let Ok(text) = std::fs::read_to_string(format!("{path}.report.json")) else {
        return 0.0;
    };
    serde_json::from_str::<serde_json::Value>(&text)
        .ok()
        .and_then(|v| v.get("params")?.get(TRACE_PAD_PARAM)?.as_f64())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

/// The points of an ascending trace axis `rt` (f32, as the table stores it) inside the RT
/// window `[lo, hi]`, as an index range. The bounds are compared after the same rounding to
/// f32 the axis went through, and rounding to nearest is monotone, so every point whose RT
/// lay inside the window in f64 is kept: on a table without a trace pad the range is the
/// whole axis. A padded point within half an f32 step of a bound (under 0.5 ms at a 2 h
/// gradient) is kept as well.
pub fn window_span(rt: &[f32], lo: f64, hi: f64) -> std::ops::Range<usize> {
    let (lo, hi) = (lo as f32, hi as f32);
    let a = rt.partition_point(|&r| r < lo);
    let b = rt.partition_point(|&r| r <= hi).max(a);
    a..b
}

/// The (name, version) a chromatogram table records: its layout, whether it carries
/// per-point ion mobility, and whether its traces hold one point per Q1 cycle (the
/// `q1_class` column; [`mumdia_core::schema::artifact::chromatograms_q1t`]).
pub fn recorded_schema(path: &str) -> Result<(&'static str, u32)> {
    let tf = TableFile::open(path)?;
    let layout = Layout::of(&tf)?;
    let opt = Optional::of(&tf);
    Ok(mumdia_core::schema::artifact::chromatograms_q1t(
        layout.version(),
        opt.im,
        opt.q1_class,
    ))
}

/// Chromatogram rows gathered into one chunk of columns, in either layout. Extract fills it
/// and so does [`rewrite`], so the column set and order are defined once.
#[derive(Default)]
pub struct Rows {
    pub cid: Vec<u32>,
    pub name: Vec<String>,
    pub frag_mz: Vec<f64>,
    pub frag_obs_mz: Vec<f64>,
    pub predicted_intensity: Vec<f32>,
    pub rt: Vec<Vec<f32>>,
    pub intensity: Vec<Vec<f32>>,
    /// v2 only.
    pub trace_offset: Vec<u32>,
    pub trace_len: Vec<u32>,
    /// Per-point 1/K0, one list per row, only on a 4D table (`Optional::im`).
    pub im: Vec<Vec<f32>>,
    /// The row's Q1 decision, only on a table with cycle traces (`Optional::q1_class`).
    pub q1_class: Vec<f32>,
}

impl Rows {
    /// The chunk's traces in bytes, for the writer's memory report.
    pub fn trace_bytes(&self) -> usize {
        crate::memlog::bytes_of_nested(&self.rt)
            + crate::memlog::bytes_of_nested(&self.intensity)
            + crate::memlog::bytes_of_nested(&self.im)
    }

    /// The columns of a table in `layout`, with the optional ones `opt` names: every table
    /// extract writes has both, a table from before `frag_obs_mz` existed has no such
    /// column, and quant's test tables carry neither.
    pub fn into_cols(self, layout: Layout, opt: Optional) -> Vec<Col> {
        let mut cols = vec![
            Col::U32("candidate_id".into(), self.cid),
            Col::Str("frag_name".into(), self.name),
        ];
        if opt.frag_mz {
            cols.push(Col::F64("frag_mz".into(), self.frag_mz));
        }
        if opt.frag_obs_mz {
            cols.push(Col::F64("frag_obs_mz".into(), self.frag_obs_mz));
        }
        cols.extend([
            Col::F32("predicted_intensity".into(), self.predicted_intensity),
            // LargeList (64-bit offsets): the total chromatogram list-value count can exceed
            // the ~2.1B limit of a 32-bit ListArray offset buffer when extraction accepts a
            // very large candidate set (e.g. gates opened up).
            // The names follow the layout: v2's lists are not v1's lists (module docs).
            Col::LargeListF32(layout.rt_column().into(), self.rt),
            Col::LargeListF32(layout.intensity_column().into(), self.intensity),
        ]);
        if layout == Layout::V2 {
            cols.push(Col::U32(TRACE_OFFSET.into(), self.trace_offset));
            cols.push(Col::U32(TRACE_LEN.into(), self.trace_len));
        }
        if opt.im {
            cols.push(Col::LargeListF32(layout.im_column().into(), self.im));
        }
        if opt.q1_class {
            cols.push(Col::F32(Q1_CLASS.into(), self.q1_class));
        }
        cols
    }
}

#[inline]
fn push_flat_slice(offsets: &mut Vec<i64>, values: &mut Vec<f32>, slice: &[f32]) {
    if offsets.is_empty() {
        offsets.push(0);
    }
    values.extend_from_slice(slice);
    offsets.push(values.len() as i64);
}

#[inline]
fn push_flat_empty(offsets: &mut Vec<i64>, values: &[f32]) {
    if offsets.is_empty() {
        offsets.push(0);
    }
    offsets.push(values.len() as i64);
}

#[inline]
fn normalize_empty_offsets(offsets: &mut Vec<i64>, no_rows: bool) {
    if no_rows && offsets.is_empty() {
        offsets.push(0);
    }
}

/// Flat CSR counterpart to [`Rows`]: stores list columns as contiguous Arrow `LargeList`
/// buffers (`i64` offsets + `f32` values) so [`FlatRows::into_cols`] hands them directly
/// to [`Col::LargeListF32Flat`] with zero per-row `Vec<f32>` allocations and zero builder
/// copy.
///
/// `frag_name` remains `Vec<String>` because `mumdia-io/src/table.rs` currently exposes
/// `Col::Str` only (moving `Vec<String>` directly into `StringArray::from` without copy).
#[derive(Default)]
pub struct FlatRows {
    pub cid: Vec<u32>,
    pub name: Vec<String>,
    pub frag_mz: Vec<f64>,
    pub frag_obs_mz: Vec<f64>,
    pub predicted_intensity: Vec<f32>,
    pub rt_offsets: Vec<i64>,
    pub rt_values: Vec<f32>,
    pub int_offsets: Vec<i64>,
    pub int_values: Vec<f32>,
    /// v2 only.
    pub trace_offset: Vec<u32>,
    pub trace_len: Vec<u32>,
    /// Per-point 1/K0, only on a 4D table (`Optional::im`).
    pub im_offsets: Vec<i64>,
    pub im_values: Vec<f32>,
    /// The row's Q1 decision, only on a table with cycle traces (`Optional::q1_class`).
    pub q1_class: Vec<f32>,
}

impl FlatRows {
    /// Pre-size a chunk of `rows` rows for `layout` and `opt`. Offset buffers are seeded
    /// with the leading `0`; value buffers start empty (call
    /// [`FlatRows::reserve_trace_values`] when exact totals are known).
    pub fn with_capacity(rows: usize, layout: Layout, opt: Optional) -> FlatRows {
        let mut rt_offsets = Vec::with_capacity(rows.saturating_add(1));
        rt_offsets.push(0);
        let mut int_offsets = Vec::with_capacity(rows.saturating_add(1));
        int_offsets.push(0);
        let im_offsets = if opt.im {
            let mut v = Vec::with_capacity(rows.saturating_add(1));
            v.push(0);
            v
        } else {
            Vec::new()
        };
        FlatRows {
            cid: Vec::with_capacity(rows),
            name: Vec::with_capacity(rows),
            frag_mz: if opt.frag_mz {
                Vec::with_capacity(rows)
            } else {
                Vec::new()
            },
            frag_obs_mz: if opt.frag_obs_mz {
                Vec::with_capacity(rows)
            } else {
                Vec::new()
            },
            predicted_intensity: Vec::with_capacity(rows),
            rt_offsets,
            rt_values: Vec::new(),
            int_offsets,
            int_values: Vec::new(),
            trace_offset: if layout == Layout::V2 {
                Vec::with_capacity(rows)
            } else {
                Vec::new()
            },
            trace_len: if layout == Layout::V2 {
                Vec::with_capacity(rows)
            } else {
                Vec::new()
            },
            im_offsets,
            im_values: Vec::new(),
            q1_class: if opt.q1_class {
                Vec::with_capacity(rows)
            } else {
                Vec::new()
            },
        }
    }

    /// Reserve capacity in the contiguous `f32` value buffers when exact totals are known.
    pub fn reserve_trace_values(&mut self, rt_values: usize, int_values: usize, im_values: usize) {
        self.rt_values.reserve(rt_values);
        self.int_values.reserve(int_values);
        self.im_values.reserve(im_values);
    }

    /// Append one v1 (untrimmed) trace row. All validation runs before mutating any buffer.
    pub fn push_v1_trace(
        &mut self,
        rt: &[f32],
        intensity: &[f32],
        im: Option<&[f32]>,
    ) -> Result<()> {
        if let Some(im_slice) = im {
            if im_slice.len() != intensity.len() {
                bail!(
                    "chromatogram flat v1 row has {} mobility values for {} intensity points",
                    im_slice.len(),
                    intensity.len()
                );
            }
        }
        if rt.len() != intensity.len() {
            bail!(
                "chromatogram flat v1 row has {} retention-time points but {} intensity points",
                rt.len(),
                intensity.len()
            );
        }
        let prior_rows = self.rt_offsets.len().saturating_sub(1);
        let im_rows = self.im_offsets.len().saturating_sub(1);
        if im.is_some() && prior_rows > 0 && im_rows != prior_rows {
            bail!(
                "chromatogram flat rows received mobility values for row {prior_rows} \
                 without mobility on earlier rows"
            );
        }
        if im.is_none() && im_rows > 0 {
            bail!(
                "chromatogram flat rows omitted mobility values for row {prior_rows} \
                 after mobility on earlier rows"
            );
        }
        push_flat_slice(&mut self.rt_offsets, &mut self.rt_values, rt);
        push_flat_slice(&mut self.int_offsets, &mut self.int_values, intensity);
        if let Some(im_slice) = im {
            push_flat_slice(&mut self.im_offsets, &mut self.im_values, im_slice);
        }
        Ok(())
    }

    /// The chunk's flat trace buffers (`i64` offsets and `f32` values) in bytes, for the
    /// writer's memory report.
    pub fn trace_bytes(&self) -> usize {
        crate::memlog::bytes_of(&self.rt_offsets)
            + crate::memlog::bytes_of(&self.rt_values)
            + crate::memlog::bytes_of(&self.int_offsets)
            + crate::memlog::bytes_of(&self.int_values)
            + crate::memlog::bytes_of(&self.im_offsets)
            + crate::memlog::bytes_of(&self.im_values)
    }

    /// Total uncompressed Arrow payload bytes held by this chunk: flat trace buffers, scalar
    /// columns, and `frag_name` `i32` offsets plus UTF-8 bytes.
    pub fn uncompressed_bytes(&self) -> usize {
        let name_bytes: usize = self.name.iter().map(String::len).sum();
        self.trace_bytes()
            + crate::memlog::bytes_of(&self.cid)
            + crate::memlog::bytes_of(&self.frag_mz)
            + crate::memlog::bytes_of(&self.frag_obs_mz)
            + crate::memlog::bytes_of(&self.predicted_intensity)
            + crate::memlog::bytes_of(&self.trace_offset)
            + crate::memlog::bytes_of(&self.trace_len)
            + crate::memlog::bytes_of(&self.q1_class)
            + self.name.len() * std::mem::size_of::<i32>()
            + name_bytes
    }

    /// The columns of a table in `layout`, with the optional ones `opt` names, handing the
    /// flat buffers directly to [`Col::LargeListF32Flat`]. Exact column order, names, and
    /// Arrow types match [`Rows::into_cols`].
    pub fn into_cols(mut self, layout: Layout, opt: Optional) -> Vec<Col> {
        let no_rows = self.cid.is_empty();
        normalize_empty_offsets(&mut self.rt_offsets, no_rows);
        normalize_empty_offsets(&mut self.int_offsets, no_rows);
        if opt.im {
            normalize_empty_offsets(&mut self.im_offsets, no_rows);
        }
        let mut cols = vec![
            Col::U32("candidate_id".into(), self.cid),
            Col::Str("frag_name".into(), self.name),
        ];
        if opt.frag_mz {
            cols.push(Col::F64("frag_mz".into(), self.frag_mz));
        }
        if opt.frag_obs_mz {
            cols.push(Col::F64("frag_obs_mz".into(), self.frag_obs_mz));
        }
        cols.extend([
            Col::F32("predicted_intensity".into(), self.predicted_intensity),
            Col::LargeListF32Flat(layout.rt_column().into(), self.rt_offsets, self.rt_values),
            Col::LargeListF32Flat(
                layout.intensity_column().into(),
                self.int_offsets,
                self.int_values,
            ),
        ]);
        if layout == Layout::V2 {
            cols.push(Col::U32(TRACE_OFFSET.into(), self.trace_offset));
            cols.push(Col::U32(TRACE_LEN.into(), self.trace_len));
        }
        if opt.im {
            cols.push(Col::LargeListF32Flat(
                layout.im_column().into(),
                self.im_offsets,
                self.im_values,
            ));
        }
        if opt.q1_class {
            cols.push(Col::F32(Q1_CLASS.into(), self.q1_class));
        }
        cols
    }
}

/// A writer for a chromatogram table in `layout`, laid out as extract lays it out:
/// `row_group_rows` rows per row group and the axis column (`rt`, v2 `rt_axis`) written
/// PLAIN. Every fragment row of a v1 candidate carries the same axis, and snappy shortens
/// those repeated PLAIN runs far better than a dictionary's bit-packed indices (AIF
/// chromatograms 12.0% smaller; docs/03 "Float encodings planned from the first rows"). In
/// v2 the column holds about one axis per candidate and mostly empty lists, and PLAIN is
/// kept there as well: against a dictionary axis it measured 2.7% smaller on an AIF run and
/// 3.2% and 0.3% larger on an entrapment and an Astral run (docs/15_data_dictionary.md
/// "Layout v2"), which is no case for a second rule.
pub fn writer(path: &str, row_group_rows: usize, layout: Layout) -> TableWriter {
    TableWriter::new(path)
        .with_row_group_rows(row_group_rows)
        .with_plain_column(layout.rt_column())
}

/// One row of a chromatogram table in its v1 form, as [`for_each_row`] hands it over.
pub struct DenseRow<'a> {
    pub cid: u32,
    pub name: &'a str,
    /// `None` when the table has no such column.
    pub frag_mz: Option<f64>,
    pub frag_obs_mz: Option<f64>,
    pub predicted_intensity: f32,
    pub rt: &'a [f32],
    pub intensity: &'a [f32],
    /// Per-point 1/K0 of a 4D table, as long as `intensity`; `None` on a 3D table.
    pub im: Option<&'a [f32]>,
    /// The row's Q1 decision of a table with cycle traces; `None` without the column.
    pub q1_class: Option<f32>,
}

/// Call `f` with every row of `tf`, in table order and in its v1 form, whichever layout the
/// table has. `tf` is a whole file, or a span that starts at a row group or at a
/// candidate's first row.
pub fn for_each_row(tf: &TableFile, mut f: impl FnMut(&DenseRow) -> Result<()>) -> Result<()> {
    let layout = Layout::of(tf)?;
    let opt = Optional::of(tf);
    let mut cols = vec!["candidate_id", "frag_name", "predicted_intensity"];
    if opt.frag_mz {
        cols.push("frag_mz");
    }
    if opt.frag_obs_mz {
        cols.push("frag_obs_mz");
    }
    cols.extend_from_slice(layout.trace_columns());
    if opt.im {
        cols.push(layout.im_column());
    }
    if opt.q1_class {
        cols.push(Q1_CLASS);
    }
    let (rt_col, int_col, im_col) = (
        layout.rt_column(),
        layout.intensity_column(),
        layout.im_column(),
    );
    let mut dec = Decoder::new();
    for b in tf.batches(Some(&cols), 1 << 12)? {
        let b = b?;
        let col = |name: &str| -> Result<&ArrayRef> {
            let i = b
                .schema()
                .index_of(name)
                .map_err(|_| anyhow!("chromatograms batch has no column '{name}'"))?;
            Ok(b.column(i))
        };
        let cid = col("candidate_id")?
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| anyhow!("chromatograms column 'candidate_id' is not u32"))?;
        let name = col("frag_name")?
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| anyhow!("chromatograms column 'frag_name' is not utf8"))?;
        let fmz = if opt.frag_mz {
            Some(
                col("frag_mz")?
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| anyhow!("chromatograms column 'frag_mz' is not f64"))?,
            )
        } else {
            None
        };
        let obsmz = if opt.frag_obs_mz {
            Some(
                col("frag_obs_mz")?
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| anyhow!("chromatograms column 'frag_obs_mz' is not f64"))?,
            )
        } else {
            None
        };
        let pint = col("predicted_intensity")?
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| anyhow!("chromatograms column 'predicted_intensity' is not f32"))?;
        let rt = ListF32::of(col(rt_col)?, rt_col)?;
        let int = ListF32::of(col(int_col)?, int_col)?;
        let im = if opt.im {
            Some(ListF32::of(col(im_col)?, im_col)?)
        } else {
            None
        };
        let q1c = if opt.q1_class {
            Some(
                col(Q1_CLASS)?
                    .as_any()
                    .downcast_ref::<Float32Array>()
                    .ok_or_else(|| anyhow!("chromatograms column '{Q1_CLASS}' is not f32"))?,
            )
        } else {
            None
        };
        let trace = match layout {
            Layout::V1 => None,
            Layout::V2 => Some(TraceCols::of(&b)?),
        };
        for k in 0..b.num_rows() {
            let c = cid.value(k);
            let rt_k = rt.row_slice(k, rt_col)?;
            let int_k = int.row_slice(k, int_col)?;
            let im_k = match &im {
                Some(a) => Some(a.row_slice(k, im_col)?),
                None => None,
            };
            let (rt_k, int_k, im_k) = match (&trace, im_k) {
                (None, im_k) => (rt_k, int_k, im_k),
                (Some(t), None) => {
                    let (r, i) = dec.row(c, rt_k, int_k, t.offset(k), t.len(k))?;
                    (r, i, None)
                }
                (Some(t), Some(m)) => {
                    let (r, i, m) = dec.row_im(c, rt_k, int_k, m, t.offset(k), t.len(k))?;
                    (r, i, Some(m))
                }
            };
            f(&DenseRow {
                cid: c,
                name: if name.is_null(k) { "" } else { name.value(k) },
                frag_mz: fmz.map(|a| a.value(k)),
                frag_obs_mz: obsmz.map(|a| a.value(k)),
                predicted_intensity: pint.value(k),
                rt: rt_k,
                intensity: int_k,
                im: im_k,
                q1_class: q1c.map(|a| a.value(k)),
            })?;
        }
    }
    Ok(())
}

/// Rewrite the chromatogram table `src` (either layout) as `out` in `layout`, with
/// `row_group_rows` rows per row group. The rows, their order and every value are kept; the
/// layout, and so the bytes, change. For converting an existing artifact, for readers that
/// only understand v1, and for the tests that compare the layouts at every row-group size.
pub fn rewrite(src: &str, out: &str, layout: Layout, row_group_rows: usize) -> Result<u64> {
    if std::path::Path::new(src) == std::path::Path::new(out) {
        bail!("chromatograms rewrite: the output {out} is the input");
    }
    rewrite_into(
        src,
        layout,
        row_group_rows,
        writer(out, row_group_rows, layout),
    )
}

/// [`rewrite`] into a writer of the caller's, which must cut row groups every
/// `row_group_rows` rows.
fn rewrite_into(
    src: &str,
    layout: Layout,
    row_group_rows: usize,
    mut w: TableWriter,
) -> Result<u64> {
    let tf = TableFile::open(src)?;
    let opt = Optional::of(&tf);
    let mut enc = Encoder::new(row_group_rows);
    // Flushed on the row-group grid, which keeps the chunks bounded; the writer cuts the
    // row groups itself.
    let chunk = row_group_rows.clamp(1, ROW_GROUP_ROWS);
    let mut rows = FlatRows::with_capacity(chunk, layout, opt);
    for_each_row(&tf, |r| {
        rows.cid.push(r.cid);
        rows.name.push(r.name.to_string());
        if opt.frag_mz {
            rows.frag_mz.push(r.frag_mz.unwrap_or(0.0));
        }
        if opt.frag_obs_mz {
            rows.frag_obs_mz.push(r.frag_obs_mz.unwrap_or(0.0));
        }
        rows.predicted_intensity.push(r.predicted_intensity);
        if opt.q1_class {
            rows.q1_class.push(r.q1_class.unwrap_or(f32::NAN));
        }
        let im_opt = opt.im.then(|| r.im.unwrap_or(&[]));
        match layout {
            Layout::V1 => rows.push_v1_trace(r.rt, r.intensity, im_opt)?,
            Layout::V2 => enc.encode_into(&mut rows, r.cid, r.rt, r.intensity, im_opt)?,
        }
        if rows.cid.len() >= chunk {
            let flushed = std::mem::replace(&mut rows, FlatRows::with_capacity(chunk, layout, opt));
            w.write_cols(flushed.into_cols(layout, opt))?;
        }
        Ok(())
    })
    .with_context(|| format!("rewriting {src}"))?;
    // Also the chunk that fixes the schema when the source has no row.
    w.write_cols(rows.into_cols(layout, opt))?;
    w.close()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_appended_trace_is_the_rebuilt_row_bit_for_bit() {
        // Rows of one candidate: the axis row, an interior run, a run at each edge, the
        // whole trace, a -0.0 inside the run, and an unobserved fragment.
        let axis = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        let rows: [(&[f32], &[f32], u32, u32); 6] = [
            (&axis, &[7.0, 8.0], 1, 5),
            (&[], &[9.0], 0, 5),
            (&[], &[6.0, -0.0], 3, 5),
            (&[], &[1.0, 2.0, 3.0, 4.0, 5.0], 0, 5),
            (&[], &[0.5, 0.25, 0.125], 2, 5),
            (&[], &[], 0, 0),
        ];
        let (mut a, mut b) = (Decoder::new(), Decoder::new());
        let mut out = vec![42.0f32];
        for (rt, stored, off, len) in rows {
            let (want_rt, want) = a.row(3, rt, stored, off, len).unwrap();
            let (want_rt, want) = (want_rt.to_vec(), want.to_vec());
            let got_rt = b.axis(3, rt, stored, off, len).unwrap().to_vec();
            let start = out.len();
            append_dense(stored, off, len, &mut out);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got_rt), bits(&want_rt));
            assert_eq!(bits(&out[start..]), bits(&want));
        }
        assert_eq!(out[0], 42.0);
    }

    /// A cycle-trace table (`extract.q1_traces`) records chromatograms v5 (layout 1) or v6
    /// (layout 2) by its `q1_class` column, and a rewrite into the other layout keeps every
    /// row's class.
    #[test]
    fn a_table_with_q1_class_records_v5_or_v6_and_keeps_it_through_a_rewrite() {
        let rows = || -> Rows {
            let mut r = Rows::default();
            for k in 0..40u32 {
                r.cid.push(k / 4);
                r.name.push(format!("y{}", k % 4));
                r.frag_mz.push(300.0 + k as f64);
                r.frag_obs_mz.push(300.0 + k as f64);
                r.predicted_intensity.push(1.0);
                r.rt.push(vec![10.0, 11.0, 12.0]);
                r.intensity.push(vec![0.0, k as f32, 1.0]);
                r.q1_class
                    .push(if k % 4 == 3 { f32::NAN } else { (k % 3) as f32 });
            }
            r
        };
        let opt = Optional {
            q1_class: true,
            ..Optional::ALL
        };
        let src = scratch("q1c_v1.parquet");
        let mut w = writer(&src, 16, Layout::V1);
        w.write_cols(rows().into_cols(Layout::V1, opt)).unwrap();
        w.close().unwrap();
        assert_eq!(
            recorded_schema(&src).unwrap(),
            mumdia_core::schema::artifact::CHROMATOGRAMS_V5
        );
        let v2 = scratch("q1c_v2.parquet");
        rewrite(&src, &v2, Layout::V2, 16).unwrap();
        assert_eq!(
            recorded_schema(&v2).unwrap(),
            mumdia_core::schema::artifact::CHROMATOGRAMS_V6
        );
        let back = scratch("q1c_back.parquet");
        rewrite(&v2, &back, Layout::V1, 16).unwrap();
        let mut seen: Vec<(f32, Vec<f32>)> = Vec::new();
        for_each_row(&TableFile::open(&back).unwrap(), |r| {
            seen.push((r.q1_class.unwrap(), r.intensity.to_vec()));
            Ok(())
        })
        .unwrap();
        let want = rows();
        assert_eq!(seen.len(), want.cid.len());
        for (k, (c, it)) in seen.iter().enumerate() {
            assert_eq!(c.to_bits(), want.q1_class[k].to_bits(), "row {k}");
            assert_eq!(it, &want.intensity[k]);
        }
        // A table without the column records the plain layout, as before.
        let plain = scratch("q1c_plain.parquet");
        let mut w = writer(&plain, 16, Layout::V1);
        w.write_cols(rows().into_cols(Layout::V1, Optional::ALL))
            .unwrap();
        w.close().unwrap();
        assert_eq!(
            recorded_schema(&plain).unwrap(),
            mumdia_core::schema::artifact::CHROMATOGRAMS
        );
    }

    fn scratch(name: &str) -> String {
        let dir = std::env::temp_dir().join(format!("mumdia_chromatograms_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name).to_string_lossy().to_string()
    }

    /// A 4D table written with row groups in flight (the 4D extract writer) is the file the
    /// serial writer writes, in both layouts, and records its IM schema; a table without the
    /// list records the plain layout.
    #[test]
    fn row_groups_in_flight_write_the_serial_writers_table() {
        let rows = |with_im: bool| -> Rows {
            let mut r = Rows::default();
            for k in 0..900u32 {
                let n = (k % 7) as usize;
                r.cid.push(k / 3);
                r.name.push(format!("y{}", k % 3));
                r.frag_mz.push(300.0 + k as f64);
                r.frag_obs_mz.push(300.0 + k as f64);
                r.predicted_intensity.push(1.0);
                r.rt.push((0..n).map(|j| 10.0 + j as f32).collect());
                let it: Vec<f32> = (0..n)
                    .map(|j| if j == 0 { 0.0 } else { (k + j as u32) as f32 })
                    .collect();
                if with_im {
                    r.im.push(
                        it.iter()
                            .map(|&v| if v > 0.0 { 0.9 } else { 0.0 })
                            .collect(),
                    );
                }
                r.intensity.push(it);
            }
            r
        };
        for layout in [Layout::V1, Layout::V2] {
            for with_im in [false, true] {
                let write = |path: &str, in_flight: usize| {
                    let opt = Optional {
                        im: with_im,
                        ..Optional::ALL
                    };
                    let src = scratch(&format!("inflight_src_{layout:?}_{with_im}.parquet"));
                    let mut w = writer(&src, 64, Layout::V1);
                    w.write_cols(rows(with_im).into_cols(Layout::V1, opt))
                        .unwrap();
                    w.close().unwrap();
                    rewrite_into(
                        &src,
                        layout,
                        64,
                        writer(path, 64, layout).with_row_groups_in_flight(in_flight),
                    )
                    .unwrap();
                };
                let serial = scratch(&format!("inflight_1_{layout:?}_{with_im}.parquet"));
                let flight = scratch(&format!("inflight_16_{layout:?}_{with_im}.parquet"));
                write(&serial, 1);
                write(&flight, ROW_GROUPS_IN_FLIGHT);
                assert_eq!(
                    std::fs::read(&serial).unwrap(),
                    std::fs::read(&flight).unwrap(),
                    "{layout:?} im {with_im}"
                );
                assert_eq!(
                    recorded_schema(&flight).unwrap(),
                    mumdia_core::schema::artifact::chromatograms(layout.version(), with_im)
                );
            }
        }
    }

    /// Rows that reach every branch of the encoder: shared grid axes, an absent fragment
    /// first and in the middle, all-zero traces, a trace with no zero margin, `-0.0` and NaN
    /// inside and at the edges, a candidate whose rows change axis part-way (sparse mode),
    /// an axis that differs from the grid only in the sign of a zero, and a one-row
    /// candidate.
    fn rows_fixture() -> Vec<(u32, Vec<f32>, Vec<f32>)> {
        let grid = |n: usize, t0: f32| (0..n).map(|k| t0 + k as f32).collect::<Vec<f32>>();
        let mut v = vec![
            // Candidate 3: absent first, then grid rows, then MS1-like rows on the same grid.
            (3, vec![], vec![]),
            (3, grid(6, 10.0), vec![0.0, 0.0, 5.0, 7.0, 0.0, 0.0]),
            (3, grid(6, 10.0), vec![1.0, 0.0, 5.0, 7.0, 0.0, 2.0]),
            (3, vec![], vec![]),
            (3, grid(6, 10.0), vec![0.0; 6]),
            (3, grid(6, 10.0), vec![-0.0, 0.0, 0.0, 0.0, 0.0, f32::NAN]),
            (3, grid(6, 10.0), vec![0.0, 0.0, 0.0, 0.0, 0.0, 3.0]),
            // Candidate 4: sparse mode, a different axis on most rows, one repeated, and one
            // that differs from the one before only in the sign of a zero.
            (4, vec![1.0, 3.0], vec![2.0, 0.0]),
            (4, vec![0.0, 4.0, 9.0], vec![0.0, 1.5, 0.0]),
            (4, vec![0.0, 4.0, 9.0], vec![0.0, 0.0, 0.0]),
            (4, vec![-0.0, 4.0, 9.0], vec![0.0, 0.0, 8.0]),
            // Candidate 7: a single row.
            (7, grid(3, 50.0), vec![0.5, 0.25, 0.125]),
            // Candidate 9: only absent rows.
            (9, vec![], vec![]),
            (9, vec![], vec![]),
        ];
        // Candidate 12: a long grid.
        let g = grid(40, 100.0);
        for f in 0..5 {
            let t: Vec<f32> = (0..40)
                .map(|k| {
                    if (10 + f..20 + f).contains(&k) {
                        (k * (f + 1)) as f32
                    } else {
                        0.0
                    }
                })
                .collect();
            v.push((12, g.clone(), t));
        }
        v
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Encode `rows` at `rg` rows per row group, then decode every row group on its own.
    fn round_trip(rows: &[(u32, Vec<f32>, Vec<f32>)], rg: usize) -> Vec<EncodedRow> {
        let mut enc = Encoder::new(rg);
        let encoded: Vec<EncodedRow> = rows
            .iter()
            .map(|(c, rt, it)| enc.encode(*c, rt.clone(), it.clone()).unwrap())
            .collect();
        for (g, group) in encoded.chunks(rg).enumerate() {
            let mut dec = Decoder::new();
            for (j, e) in group.iter().enumerate() {
                let (c, rt, it) = &rows[g * rg + j];
                let (drt, dit) = dec
                    .row(*c, &e.rt, &e.intensity, e.trace_offset, e.trace_len)
                    .unwrap();
                assert_eq!(
                    bits(drt),
                    bits(rt),
                    "rt of row {} at {rg} rows per group",
                    g * rg + j
                );
                assert_eq!(
                    bits(dit),
                    bits(it),
                    "intensity of row {} at {rg}",
                    g * rg + j
                );
            }
        }
        encoded
    }

    #[test]
    fn every_row_group_decodes_on_its_own_bit_for_bit() {
        let rows = rows_fixture();
        for rg in 1..=rows.len() + 1 {
            round_trip(&rows, rg);
        }
        // At one row per group every observed row carries its own axis.
        let one = round_trip(&rows, 1);
        for (e, (_, rt, _)) in one.iter().zip(&rows) {
            assert_eq!(e.rt.len(), rt.len());
        }
    }

    #[test]
    fn the_encoder_drops_repeated_axes_and_zero_margins() {
        let rows = rows_fixture();
        let e = round_trip(&rows, 1 << 16);
        // Candidate 3: the first observed row carries the grid, the later ones do not.
        assert_eq!(e[1].rt.len(), 6);
        for i in [2, 4, 5, 6] {
            assert!(e[i].rt.is_empty(), "row {i} repeats the grid");
        }
        assert_eq!((e[0].trace_len, e[3].trace_len), (0, 0));
        assert_eq!(
            (e[1].trace_offset, e[1].intensity.clone()),
            (2, vec![5.0, 7.0])
        );
        // No zero margin: stored whole, from offset 0.
        assert_eq!((e[2].trace_offset, e[2].intensity.len()), (0, 6));
        // All zero: nothing stored, the length kept.
        assert_eq!((e[4].trace_len, e[4].intensity.len()), (6, 0));
        // `-0.0` and NaN are values, not margins.
        assert_eq!((e[5].trace_offset, e[5].intensity.len()), (0, 6));
        assert_eq!((e[6].trace_offset, e[6].intensity.clone()), (5, vec![3.0]));
        // Sparse candidate 4: a new axis is written, a repeated one is not, and an axis that
        // differs only in the sign of a zero is a different axis.
        assert!(!e[7].rt.is_empty() && !e[8].rt.is_empty());
        assert!(e[9].rt.is_empty());
        assert_eq!(bits(&e[10].rt), bits(&[-0.0, 4.0, 9.0]));
        // Candidate 12 carries its axis once.
        let axes: usize = e[14..19].iter().filter(|r| !r.rt.is_empty()).count();
        assert_eq!(axes, 1);
    }

    #[test]
    fn a_row_without_its_axis_is_an_error_not_a_guess() {
        let rows = rows_fixture();
        let e = round_trip(&rows, 1 << 16);
        // Row 2 needs the axis row 1 carried. Read from row 2, it has none.
        let mut dec = Decoder::new();
        let err = dec
            .row(
                3,
                &e[2].rt,
                &e[2].intensity,
                e[2].trace_offset,
                e[2].trace_len,
            )
            .unwrap_err();
        assert!(format!("{err}").contains("no retention-time axis"), "{err}");
        // Another candidate's axis is not borrowed either.
        let mut dec = Decoder::new();
        dec.skip(
            7,
            &e[11].rt,
            &e[11].intensity,
            e[11].trace_offset,
            e[11].trace_len,
        )
        .unwrap();
        assert!(dec
            .row(
                3,
                &e[2].rt,
                &e[2].intensity,
                e[2].trace_offset,
                e[2].trace_len
            )
            .is_err());
        // `skip` over the rows before it is what makes the read possible.
        let mut dec = Decoder::new();
        dec.skip(
            3,
            &e[1].rt,
            &e[1].intensity,
            e[1].trace_offset,
            e[1].trace_len,
        )
        .unwrap();
        let (rt, it) = dec
            .row(
                3,
                &e[2].rt,
                &e[2].intensity,
                e[2].trace_offset,
                e[2].trace_len,
            )
            .unwrap();
        assert_eq!((bits(rt), bits(it)), (bits(&rows[2].1), bits(&rows[2].2)));
        // Stored values past the trace, and an absent row that stores values, are refused.
        assert!(Decoder::new()
            .row(1, &[1.0, 2.0], &[1.0, 1.0], 1, 2)
            .is_err());
        assert!(Decoder::new().row(1, &[], &[1.0], 0, 0).is_err());
        assert!(Decoder::new().row(1, &[1.0], &[], 0, 2).is_err());
    }

    #[test]
    fn a_mismatched_v1_row_is_refused_by_the_encoder() {
        let mut enc = Encoder::new(8);
        assert!(enc.encode(1, vec![1.0, 2.0], vec![1.0]).is_err());
    }

    #[test]
    fn encode_pretrimmed_axis_and_stored_run_match_encode_im_bits() {
        let nan_a = f32::from_bits(0x7fc0_0000);
        let nan_b = f32::from_bits(0x7fc0_0001);
        type ChromRowCase = (u32, Vec<f32>, Vec<f32>, Vec<f32>);
        let mut rows: Vec<ChromRowCase> = vec![
            // Candidate 1: all-zero skeleton row first, repeated grid, empty row, and repeated
            // grid again (trace_len > 0 emits axis; trace_len == 0 keeps open).
            (
                1,
                vec![10.0, 11.0, 12.0, 13.0],
                vec![0.0, 0.0, 0.0, 0.0],
                vec![0.0, 0.0, 0.0, 0.0],
            ),
            (
                1,
                vec![10.0, 11.0, 12.0, 13.0],
                vec![0.0, 5.0, 7.0, 0.0],
                vec![0.0, 0.91, 0.92, 0.0],
            ),
            (1, vec![], vec![], vec![]),
            (
                1,
                vec![10.0, 11.0, 12.0, 13.0],
                vec![-0.0, 0.0, 0.0, nan_a],
                vec![0.81, 0.0, 0.0, 0.84],
            ),
            // Candidate 2: empty row first, changing axes mid-candidate, -0.0 vs +0.0,
            // identical NaN payload (deduped) vs distinct NaN payload (emitted), and a
            // skeleton row on the new axis.
            (2, vec![], vec![], vec![]),
            (
                2,
                vec![0.0, nan_a, 2.0],
                vec![0.0, 3.0, 0.0],
                vec![0.0, 0.95, 0.0],
            ),
            (
                2,
                vec![0.0, nan_a, 2.0],
                vec![1.0, 2.0, 4.0],
                vec![0.91, 0.92, 0.93],
            ),
            (
                2,
                vec![-0.0, nan_a, 2.0],
                vec![0.0, 0.0, 0.0],
                vec![0.0, 0.0, 0.0],
            ),
            (
                2,
                vec![-0.0, nan_b, 2.0],
                vec![0.0, 0.0, 9.0],
                vec![0.0, 0.0, 0.99],
            ),
            (2, vec![1.0, 4.0], vec![6.0, 0.0], vec![0.88, 0.0]),
            // Candidate 3: only empty rows, followed by candidate 4 on a shared axis.
            (3, vec![], vec![], vec![]),
            (3, vec![], vec![], vec![]),
            (
                4,
                vec![20.0, 21.0, 22.0],
                vec![0.0, 0.0, 0.0],
                vec![0.0, 0.0, 0.0],
            ),
            (
                4,
                vec![20.0, 21.0, 22.0],
                vec![0.0, 8.0, 0.0],
                vec![0.0, 1.01, 0.0],
            ),
        ];
        for (cid, rt, it) in rows_fixture() {
            let im = it
                .iter()
                .map(|&v| if v.to_bits() != 0 { 0.95 } else { 0.0 })
                .collect();
            rows.push((cid + 100, rt, it, im));
        }

        // Verify bit-for-bit equivalence with Encoder::encode_im across v2 and v4 (im)
        // at every row-group size from 1 (mid-candidate seams) past the table end.
        for with_im in [false, true] {
            for rg in 1..=rows.len() + 1 {
                let mut ref_enc = Encoder::new(rg);
                let mut pre_enc = Encoder::new(rg);
                let mut pre_axes = Vec::with_capacity(rows.len());
                for (j, (cid, rt, it, im)) in rows.iter().enumerate() {
                    let im_opt = if with_im { Some(im.clone()) } else { None };
                    let want = ref_enc
                        .encode_im(*cid, rt.clone(), it.clone(), im_opt)
                        .unwrap();
                    let trace_len = u32::try_from(rt.len()).unwrap();
                    let got_rt = pre_enc.encode_pretrimmed_axis(*cid, rt, trace_len).unwrap();
                    let (lo, hi) = stored_run(it);
                    let got_it = it[lo..hi].to_vec();
                    let got_im = if with_im {
                        im[lo..hi].to_vec()
                    } else {
                        Vec::new()
                    };
                    assert_eq!(
                        bits(&got_rt),
                        bits(&want.rt),
                        "rt row={j} rg={rg} im={with_im}"
                    );
                    assert_eq!(
                        bits(&got_it),
                        bits(&want.intensity),
                        "intensity row={j} rg={rg} im={with_im}"
                    );
                    assert_eq!(
                        bits(&got_im),
                        bits(&want.im),
                        "im row={j} rg={rg} im={with_im}"
                    );
                    assert_eq!(
                        lo as u32, want.trace_offset,
                        "offset row={j} rg={rg} im={with_im}"
                    );
                    assert_eq!(
                        trace_len, want.trace_len,
                        "len row={j} rg={rg} im={with_im}"
                    );
                    pre_axes.push(got_rt);
                }

                if rg == rows.len() + 1 {
                    // Row 0 is all-zero skeleton with trace_len > 0: emits rt_axis.
                    assert_eq!(bits(&pre_axes[0]), bits(&rows[0].1));
                    // Row 1 repeats candidate 1's axis: omitted.
                    assert!(pre_axes[1].is_empty());
                    // Row 2 is empty (trace_len == 0): omitted, and row 3 stays deduped.
                    assert!(pre_axes[2].is_empty());
                    assert!(pre_axes[3].is_empty());
                    // Row 6 repeats row 5's NaN axis bit-for-bit: omitted.
                    assert!(pre_axes[6].is_empty());
                    // Row 7 changes +0.0 to -0.0 on a skeleton row: emitted.
                    assert_eq!(bits(&pre_axes[7]), bits(&rows[7].1));
                    // Row 8 changes NaN payload: emitted.
                    assert_eq!(bits(&pre_axes[8]), bits(&rows[8].1));
                    // Row 9 changes axis length mid-candidate: emitted.
                    assert_eq!(bits(&pre_axes[9]), bits(&rows[9].1));
                } else if rg == 1 {
                    // Every row with trace_len > 0 emits its axis at rg = 1.
                    for (j, axis) in pre_axes.iter().enumerate() {
                        assert_eq!(bits(axis), bits(&rows[j].1), "rg=1 row {j}");
                    }
                } else if rg == 2 {
                    // Row 2 (empty) opens group 1, resetting open so row 3 emits its axis.
                    assert_eq!(bits(&pre_axes[3]), bits(&rows[3].1));
                }
            }
        }

        // Validation error matches encode_im when rt.len() != trace_len.
        let mut ref_enc = Encoder::new(8);
        let mut pre_enc = Encoder::new(8);
        let ref_err = ref_enc
            .encode_im(7, vec![1.0, 2.0], vec![1.0], None)
            .unwrap_err()
            .to_string();
        let pre_err = pre_enc
            .encode_pretrimmed_axis(7, &[1.0, 2.0], 1)
            .unwrap_err()
            .to_string();
        assert_eq!(pre_err, ref_err);
        assert!(pre_enc.encode_pretrimmed_axis(7, &[1.0], 0).is_err());
    }

    /// Write `rows` as a v1 table of `rg`-row groups (List or LargeList per `large`).
    fn write_v1(path: &str, rows: &[(u32, Vec<f32>, Vec<f32>)], rg: usize) {
        let mut w = writer(path, rg, Layout::V1);
        let mut r = Rows::default();
        for (i, (c, rt, it)) in rows.iter().enumerate() {
            r.cid.push(*c);
            r.name.push(format!("y{i}"));
            r.frag_mz.push(100.0 + i as f64);
            r.frag_obs_mz.push(100.0 + i as f64 + 1e-4);
            r.predicted_intensity.push(1.0 / (i + 1) as f32);
            r.rt.push(rt.clone());
            r.intensity.push(it.clone());
        }
        w.write_cols(r.into_cols(Layout::V1, Optional::ALL))
            .unwrap();
        w.close().unwrap();
    }

    /// One row as [`for_each_row`] hands it over, every float as its bit pattern.
    type RowBits = (u32, String, u64, u64, u32, Vec<u32>, Vec<u32>);

    fn dense_rows(path: &str) -> Vec<RowBits> {
        let tf = TableFile::open(path).unwrap();
        let mut out = Vec::new();
        for_each_row(&tf, |r| {
            out.push((
                r.cid,
                r.name.to_string(),
                r.frag_mz.unwrap().to_bits(),
                r.frag_obs_mz.unwrap().to_bits(),
                r.predicted_intensity.to_bits(),
                bits(r.rt),
                bits(r.intensity),
            ));
            Ok(())
        })
        .unwrap();
        out
    }

    #[test]
    fn a_rewritten_table_reads_back_as_the_source_at_every_row_group_size() {
        let rows = rows_fixture();
        let v1 = scratch("rw_v1.parquet");
        write_v1(&v1, &rows, 1 << 16);
        let want = dense_rows(&v1);
        assert_eq!(want.len(), rows.len());
        for rg in 1..=rows.len() + 1 {
            let v2 = scratch(&format!("rw_v2_{rg}.parquet"));
            assert_eq!(
                rewrite(&v1, &v2, Layout::V2, rg).unwrap(),
                rows.len() as u64
            );
            let tf = TableFile::open(&v2).unwrap();
            assert_eq!(Layout::of(&tf).unwrap(), Layout::V2);
            // The writer cut its row groups where the encoder restarted its rule.
            let groups = tf.row_group_rows();
            assert!(
                groups[..groups.len() - 1].iter().all(|&n| n == rg),
                "{groups:?}"
            );
            assert_eq!(dense_rows(&v2), want, "{rg} rows per row group");
            // Every row group on its own, as quant and the pool read them.
            let mut first = 0usize;
            let mut got = Vec::new();
            for n in groups {
                let span = tf.span(first, n).unwrap();
                for_each_row(&span, |r| {
                    got.push((r.cid, bits(r.rt), bits(r.intensity)));
                    Ok(())
                })
                .unwrap();
                first += n;
            }
            let want_traces: Vec<_> = want
                .iter()
                .map(|w| (w.0, w.5.clone(), w.6.clone()))
                .collect();
            assert_eq!(got, want_traces, "row groups read one by one at {rg}");
            // And back to v1: the same rows as the source.
            let back = scratch(&format!("rw_back_{rg}.parquet"));
            rewrite(&v2, &back, Layout::V1, 1 << 16).unwrap();
            assert_eq!(
                Layout::of(&TableFile::open(&back).unwrap()).unwrap(),
                Layout::V1
            );
            assert_eq!(dense_rows(&back), want);
        }
    }

    #[test]
    fn an_empty_table_rewrites_to_an_empty_table_of_the_layout() {
        let v1 = scratch("empty_v1.parquet");
        write_v1(&v1, &[], 16);
        let v2 = scratch("empty_v2.parquet");
        assert_eq!(rewrite(&v1, &v2, Layout::V2, 16).unwrap(), 0);
        let tf = TableFile::open(&v2).unwrap();
        assert_eq!((tf.nrows, Layout::of(&tf).unwrap()), (0, Layout::V2));
    }

    #[test]
    fn half_a_v2_schema_is_neither_layout() {
        // A v1 table with one v2 column, and a v2 table that kept a v1 list column.
        let p = scratch("half.parquet");
        let mut w = writer(&p, 16, Layout::V1);
        let mut cols = Rows::default().into_cols(Layout::V1, Optional::ALL);
        cols.push(Col::U32(TRACE_LEN.into(), Vec::new()));
        w.write_cols(cols).unwrap();
        w.close().unwrap();
        assert!(Layout::of(&TableFile::open(&p).unwrap()).is_err());
        let p = scratch("v2_with_rt.parquet");
        let mut w = writer(&p, 16, Layout::V2);
        let mut cols = Rows::default().into_cols(Layout::V2, Optional::ALL);
        cols.push(Col::LargeListF32(RT.into(), Vec::new()));
        w.write_cols(cols).unwrap();
        w.close().unwrap();
        let err = Layout::of(&TableFile::open(&p).unwrap()).unwrap_err();
        assert!(err.to_string().contains("neither layout"), "{err}");
    }

    #[test]
    fn a_reader_that_knows_only_v1_fails_on_a_v2_table() {
        // The reason the v2 lists have names of their own: a v1 projection of a v2 table
        // stops at the missing column instead of taking an empty `rt` beside a trimmed
        // trace for an observed row.
        let v1 = scratch("only_v1_src.parquet");
        write_v1(&v1, &rows_fixture(), 1 << 16);
        let v2 = scratch("only_v1_v2.parquet");
        rewrite(&v1, &v2, Layout::V2, 1 << 16).unwrap();
        let tf = TableFile::open(&v2).unwrap();
        assert!(!tf.has_column(RT) && !tf.has_column(INTENSITY));
        assert!(tf.has_column(RT_AXIS) && tf.has_column(INTENSITY_TRIMMED));
        for col in [RT, INTENSITY] {
            let read = tf
                .batches(Some(&["candidate_id", col]), 1 << 12)
                .and_then(|r| r.collect::<Result<Vec<_>>>());
            assert!(read.is_err(), "a v1 projection of '{col}' read a v2 table");
        }
        // The v1 table has the v1 names and none of the v2 ones.
        let tf = TableFile::open(&v1).unwrap();
        assert!(tf.has_column(RT) && tf.has_column(INTENSITY));
        assert!(Layout::V2.trace_columns().iter().all(|c| !tf.has_column(c)));
    }

    fn assert_flat_offsets(offsets: &[i64], values_len: usize, nrows: usize, label: &str) {
        assert_eq!(offsets.len(), nrows + 1, "{label} offset len");
        assert_eq!(offsets[0], 0, "{label} offset[0]");
        assert!(
            offsets.windows(2).all(|w| w[0] <= w[1]),
            "{label} monotonic"
        );
        assert_eq!(
            usize::try_from(*offsets.last().unwrap()).ok(),
            Some(values_len),
            "{label} offset tail"
        );
    }

    #[test]
    fn flat_rows_and_encode_into_match_encode_im_and_parquet_bytes() {
        let nan_a = f32::from_bits(0x7fc0_0000);
        let nan_b = f32::from_bits(0x7fc0_0001);
        type FixtureRow = (u32, Vec<f32>, Vec<f32>, Vec<f32>);
        let mut rows: Vec<FixtureRow> = vec![
            // All-zero skeleton row first, empty row next (hits seam at small rg), single-row
            // candidate, full non-zero trace, -0.0 and two distinct NaN payloads.
            (
                1,
                vec![10.0, 11.0, 12.0, 13.0],
                vec![0.0, 0.0, 0.0, 0.0],
                vec![0.0, 0.0, 0.0, 0.0],
            ),
            (1, vec![], vec![], vec![]),
            (
                1,
                vec![10.0, 11.0, 12.0, 13.0],
                vec![-0.0, nan_a, 0.0, nan_b],
                vec![0.81, 0.82, 0.0, 0.84],
            ),
            (
                2,
                vec![3.0, 4.0, 5.0],
                vec![1.0, 2.0, 3.0],
                vec![0.91, 0.92, 0.93],
            ),
        ];
        for (cid, rt, it) in rows_fixture() {
            let im = it
                .iter()
                .map(|&v| if v.to_bits() != 0 { 0.95 } else { 0.0 })
                .collect();
            rows.push((cid + 10, rt, it, im));
        }

        for with_im in [false, true] {
            let opt = Optional {
                im: with_im,
                ..Optional::ALL
            };
            for rg in 1..=rows.len() + 1 {
                let mut ref_enc = Encoder::new(rg);
                let mut flat_enc = Encoder::new(rg);
                let mut flat = FlatRows::with_capacity(rows.len(), Layout::V2, opt);
                let mut expected = Vec::with_capacity(rows.len());
                for (cid, rt, it, im) in &rows {
                    let im_owned = with_im.then(|| im.clone());
                    expected.push(
                        ref_enc
                            .encode_im(*cid, rt.clone(), it.clone(), im_owned)
                            .unwrap(),
                    );
                    let im_slice = with_im.then_some(im.as_slice());
                    flat_enc
                        .encode_into(&mut flat, *cid, rt, it, im_slice)
                        .unwrap();
                }
                assert_flat_offsets(&flat.rt_offsets, flat.rt_values.len(), rows.len(), "rt");
                assert_flat_offsets(
                    &flat.int_offsets,
                    flat.int_values.len(),
                    rows.len(),
                    "intensity",
                );
                if with_im {
                    assert_flat_offsets(&flat.im_offsets, flat.im_values.len(), rows.len(), "im");
                } else {
                    assert!(flat.im_offsets.is_empty() && flat.im_values.is_empty());
                }
                for (j, want) in expected.iter().enumerate() {
                    let rt_s = &flat.rt_values
                        [flat.rt_offsets[j] as usize..flat.rt_offsets[j + 1] as usize];
                    let it_s = &flat.int_values
                        [flat.int_offsets[j] as usize..flat.int_offsets[j + 1] as usize];
                    assert_eq!(
                        bits(rt_s),
                        bits(&want.rt),
                        "rt row={j} rg={rg} im={with_im}"
                    );
                    assert_eq!(
                        bits(it_s),
                        bits(&want.intensity),
                        "intensity row={j} rg={rg} im={with_im}"
                    );
                    assert_eq!(
                        flat.trace_offset[j], want.trace_offset,
                        "offset row={j} rg={rg} im={with_im}"
                    );
                    assert_eq!(
                        flat.trace_len[j], want.trace_len,
                        "len row={j} rg={rg} im={with_im}"
                    );
                    if with_im {
                        let im_s = &flat.im_values
                            [flat.im_offsets[j] as usize..flat.im_offsets[j + 1] as usize];
                        assert_eq!(
                            bits(im_s),
                            bits(&want.im),
                            "im row={j} rg={rg} im={with_im}"
                        );
                    }
                }
            }
        }

        for layout in [Layout::V1, Layout::V2] {
            for with_im in [false, true] {
                for with_q1 in [false, true] {
                    let opt = Optional {
                        frag_mz: true,
                        frag_obs_mz: true,
                        im: with_im,
                        q1_class: with_q1,
                    };
                    for rg in [1usize, 7, 64] {
                        let mut nested = Rows::default();
                        let mut flat = FlatRows::with_capacity(rows.len(), layout, opt);
                        let mut n_enc = Encoder::new(rg);
                        let mut f_enc = Encoder::new(rg);
                        for (j, (cid, rt, it, im)) in rows.iter().enumerate() {
                            let name = format!("y{}", j % 6);
                            let fmz = 250.0 + j as f64 * 1.25;
                            let obsmz = fmz + 1e-4;
                            let pred = 1.0 / (j + 1) as f32;
                            let q1 = if j % 4 == 3 { f32::NAN } else { (j % 3) as f32 };
                            nested.cid.push(*cid);
                            nested.name.push(name.clone());
                            nested.frag_mz.push(fmz);
                            nested.frag_obs_mz.push(obsmz);
                            nested.predicted_intensity.push(pred);
                            flat.cid.push(*cid);
                            flat.name.push(name);
                            flat.frag_mz.push(fmz);
                            flat.frag_obs_mz.push(obsmz);
                            flat.predicted_intensity.push(pred);
                            if with_q1 {
                                nested.q1_class.push(q1);
                                flat.q1_class.push(q1);
                            }
                            let im_slice = with_im.then_some(im.as_slice());
                            match layout {
                                Layout::V1 => {
                                    nested.rt.push(rt.clone());
                                    nested.intensity.push(it.clone());
                                    if with_im {
                                        nested.im.push(im.clone());
                                    }
                                    flat.push_v1_trace(rt, it, im_slice).unwrap();
                                }
                                Layout::V2 => {
                                    let e = n_enc
                                        .encode_im(
                                            *cid,
                                            rt.clone(),
                                            it.clone(),
                                            with_im.then(|| im.clone()),
                                        )
                                        .unwrap();
                                    nested.rt.push(e.rt);
                                    nested.intensity.push(e.intensity);
                                    nested.trace_offset.push(e.trace_offset);
                                    nested.trace_len.push(e.trace_len);
                                    if with_im {
                                        nested.im.push(e.im);
                                    }
                                    f_enc
                                        .encode_into(&mut flat, *cid, rt, it, im_slice)
                                        .unwrap();
                                }
                            }
                        }
                        let nested_p = scratch(&format!(
                            "t3c5_nested_{layout:?}_{with_im}_{with_q1}_{rg}.parquet"
                        ));
                        let flat_p = scratch(&format!(
                            "t3c5_flat_{layout:?}_{with_im}_{with_q1}_{rg}.parquet"
                        ));
                        let mut wn = writer(&nested_p, rg, layout);
                        wn.write_cols(nested.into_cols(layout, opt)).unwrap();
                        wn.close().unwrap();
                        let mut wf = writer(&flat_p, rg, layout);
                        wf.write_cols(flat.into_cols(layout, opt)).unwrap();
                        wf.close().unwrap();
                        assert_eq!(
                            std::fs::read(&flat_p).unwrap(),
                            std::fs::read(&nested_p).unwrap(),
                            "parquet bytes layout={layout:?} im={with_im} q1={with_q1} rg={rg}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn encode_same_axis_into_and_shared_grid_axis_handle_seams_and_mixed_calls() {
        struct Case {
            cid: u32,
            rt: Vec<f32>,
            it: Vec<f32>,
            im: Vec<f32>,
            tok: Option<u64>,
        }
        let grid_a = vec![10.0, 11.0, 12.0, 13.0];
        let grid_a_neg = vec![10.0, 11.0, 12.0, -13.0];
        let grid_b = vec![10.0, 11.5, 12.0, 13.0];
        let grid_c = vec![20.0, 21.0, 22.0];
        let make = |cid: u32, rt: Vec<f32>, it: Vec<f32>, tok: Option<u64>| -> Case {
            let im = it
                .iter()
                .map(|&v| if v.to_bits() != 0 { 0.9 } else { 0.0 })
                .collect();
            Case {
                cid,
                rt,
                it,
                im,
                tok,
            }
        };
        let cases = vec![
            // Row 0-1: repeated shared grid (token 1).
            make(1, grid_a.clone(), vec![0.0, 5.0, 7.0, 0.0], Some(1)),
            make(1, grid_a.clone(), vec![1.0, 0.0, 0.0, 2.0], Some(1)),
            // Row 2: empty row mid-candidate (and on seams at rg=1,2).
            make(1, vec![], vec![], None),
            // Row 3: skeleton row after empty (deduped unless seam).
            make(1, grid_a.clone(), vec![0.0, 0.0, 0.0, 0.0], Some(1)),
            // Row 4-5: untokenized identical bits preserves open_token = Some(1).
            make(1, grid_a.clone(), vec![0.0, 3.0, 0.0, 0.0], None),
            make(1, grid_a.clone(), vec![0.0, 0.0, 9.0, 0.0], Some(1)),
            // Row 6-7: new token with identical bits updates open_token = Some(2).
            make(1, grid_a.clone(), vec![2.0, 0.0, 0.0, 0.0], Some(2)),
            make(1, grid_a.clone(), vec![0.0, 4.0, 0.0, 0.0], Some(2)),
            // Row 8-9: untokenized overwrite clears open_token, so token 1 must re-emit.
            make(1, grid_a_neg, vec![0.0, 0.0, 0.0, 8.0], None),
            make(1, grid_a.clone(), vec![0.0, 1.0, 0.0, 0.0], Some(1)),
            // Row 10-13: same cid with two distinct tokens & same-length axes
            // (simulating extract.retain_top_peaks > 1).
            make(2, grid_a.clone(), vec![0.0, 5.0, 0.0, 0.0], Some(10)),
            make(2, grid_a.clone(), vec![6.0, 0.0, 0.0, 0.0], Some(10)),
            make(2, grid_b.clone(), vec![0.0, 0.0, 7.0, 0.0], Some(11)),
            make(2, grid_b.clone(), vec![0.0, 8.0, 0.0, 0.0], Some(11)),
            // Row 14-16: length change + empty row carrying a token.
            make(2, grid_c.clone(), vec![1.0, 2.0, 3.0], Some(12)),
            make(2, vec![], vec![], Some(12)),
            make(2, grid_c, vec![0.0, 9.0, 0.0], Some(12)),
            // Row 17-18: new cid reusing an older token value must still emit its axis.
            make(3, grid_a.clone(), vec![0.0, 0.0, 2.0, 0.0], Some(1)),
            make(3, grid_a.clone(), vec![4.0, 0.0, 0.0, 0.0], Some(1)),
        ];

        for rg in 1..=cases.len() + 1 {
            let mut ref_enc = Encoder::new(rg);
            let mut flat_enc = Encoder::new(rg);
            let mut mixed_enc = Encoder::new(rg);
            let opt = Optional {
                im: true,
                ..Optional::ALL
            };
            let mut flat = FlatRows::with_capacity(cases.len(), Layout::V2, opt);
            let mut shared_offs = Vec::new();
            let mut shared_vals = Vec::new();
            let mut shared_calls = 0usize;

            let mut ref_rows = Vec::with_capacity(cases.len());
            for (j, c) in cases.iter().enumerate() {
                let want = ref_enc
                    .encode_im(c.cid, c.rt.clone(), c.it.clone(), Some(c.im.clone()))
                    .unwrap();
                match c.tok {
                    Some(tok) => flat_enc
                        .encode_same_axis_into(&mut flat, c.cid, &c.rt, &c.it, Some(&c.im), tok)
                        .unwrap(),
                    None => flat_enc
                        .encode_into(&mut flat, c.cid, &c.rt, &c.it, Some(&c.im))
                        .unwrap(),
                }
                let trace_len = u32::try_from(c.rt.len()).unwrap();
                let mixed_rt = match (j % 6, c.tok) {
                    (0, _) => {
                        mixed_enc
                            .encode_im(c.cid, c.rt.clone(), c.it.clone(), Some(c.im.clone()))
                            .unwrap()
                            .rt
                    }
                    (1, _) | (2..=4, None) => mixed_enc
                        .encode_pretrimmed_axis(c.cid, &c.rt, trace_len)
                        .unwrap(),
                    (2, Some(tok)) => mixed_enc
                        .encode_shared_grid_axis(c.cid, &c.rt, trace_len, tok)
                        .unwrap(),
                    (3, Some(tok)) => {
                        if mixed_enc
                            .encode_shared_grid_axis_emit(c.cid, &c.rt, trace_len, tok)
                            .unwrap()
                        {
                            c.rt.clone()
                        } else {
                            Vec::new()
                        }
                    }
                    (4, Some(tok)) => {
                        let start = shared_vals.len();
                        mixed_enc
                            .encode_shared_grid_axis_into(
                                c.cid,
                                &c.rt,
                                trace_len,
                                tok,
                                &mut shared_offs,
                                &mut shared_vals,
                            )
                            .unwrap();
                        shared_calls += 1;
                        shared_vals[start..].to_vec()
                    }
                    (5, tok) => {
                        let mut tmp = FlatRows::default();
                        match tok {
                            Some(tok) => mixed_enc
                                .encode_same_axis_into(
                                    &mut tmp,
                                    c.cid,
                                    &c.rt,
                                    &c.it,
                                    Some(&c.im),
                                    tok,
                                )
                                .unwrap(),
                            None => mixed_enc
                                .encode_into(&mut tmp, c.cid, &c.rt, &c.it, Some(&c.im))
                                .unwrap(),
                        }
                        tmp.rt_values
                    }
                    _ => unreachable!(),
                };
                assert_eq!(bits(&mixed_rt), bits(&want.rt), "mixed rt row={j} rg={rg}");
                ref_rows.push(want);
            }
            assert_flat_offsets(&flat.rt_offsets, flat.rt_values.len(), cases.len(), "rt");
            assert_flat_offsets(
                &flat.int_offsets,
                flat.int_values.len(),
                cases.len(),
                "intensity",
            );
            assert_flat_offsets(&flat.im_offsets, flat.im_values.len(), cases.len(), "im");
            if shared_calls > 0 {
                assert_flat_offsets(
                    &shared_offs,
                    shared_vals.len(),
                    shared_calls,
                    "shared_grid_axis_into",
                );
            }
            for (j, want) in ref_rows.iter().enumerate() {
                let rt_s =
                    &flat.rt_values[flat.rt_offsets[j] as usize..flat.rt_offsets[j + 1] as usize];
                let it_s = &flat.int_values
                    [flat.int_offsets[j] as usize..flat.int_offsets[j + 1] as usize];
                let im_s =
                    &flat.im_values[flat.im_offsets[j] as usize..flat.im_offsets[j + 1] as usize];
                assert_eq!(bits(rt_s), bits(&want.rt), "same_axis rt row={j} rg={rg}");
                assert_eq!(
                    bits(it_s),
                    bits(&want.intensity),
                    "same_axis int row={j} rg={rg}"
                );
                assert_eq!(bits(im_s), bits(&want.im), "same_axis im row={j} rg={rg}");
                assert_eq!(flat.trace_offset[j], want.trace_offset);
                assert_eq!(flat.trace_len[j], want.trace_len);
            }

            if rg == cases.len() + 1 {
                assert_eq!(bits(&ref_rows[9].rt), bits(&grid_a));
                assert_eq!(bits(&ref_rows[12].rt), bits(&grid_b));
                assert_eq!(bits(&ref_rows[17].rt), bits(&grid_a));
                for idx in [1, 3, 5, 6, 7, 11, 13, 16, 18] {
                    assert!(ref_rows[idx].rt.is_empty(), "row {idx} should dedup");
                }
            } else if rg == 3 {
                // Row 3 starts row group 1 with identical cid and token: must re-emit.
                assert_eq!(bits(&ref_rows[3].rt), bits(&grid_a));
                assert_eq!(bits(&ref_rows[12].rt), bits(&grid_b));
            }
        }
    }

    #[test]
    fn encode_into_and_push_v1_trace_errors_are_atomic() {
        let snap = |r: &FlatRows| {
            (
                r.rt_offsets.len(),
                r.rt_values.len(),
                r.int_offsets.len(),
                r.int_values.len(),
                r.im_offsets.len(),
                r.im_values.len(),
                r.trace_offset.len(),
                r.trace_len.len(),
            )
        };

        // Reference error messages from encode_im.
        let im_len_msg = Encoder::new(4)
            .encode_im(5, vec![1.0, 2.0], vec![1.0, 2.0], Some(vec![0.9]))
            .unwrap_err()
            .to_string();
        let rt_len_msg = Encoder::new(4)
            .encode_im(5, vec![1.0, 2.0], vec![1.0], None)
            .unwrap_err()
            .to_string();

        // Mid-group errors leave row, open, open_token, and FlatRows unchanged.
        let mut ref_enc = Encoder::new(2);
        let mut enc = Encoder::new(2);
        let mut rows = FlatRows::default();
        ref_enc
            .encode_im(5, vec![1.0, 2.0], vec![0.0, 3.0], Some(vec![0.0, 0.9]))
            .unwrap();
        enc.encode_same_axis_into(
            &mut rows,
            5,
            &[1.0, 2.0],
            &[0.0, 3.0],
            Some(&[0.0, 0.9]),
            77,
        )
        .unwrap();
        let before = snap(&rows);

        assert_eq!(
            enc.encode_into(&mut rows, 5, &[1.0, 2.0], &[1.0, 2.0], Some(&[0.9]))
                .unwrap_err()
                .to_string(),
            im_len_msg
        );
        assert_eq!(
            enc.encode_into(&mut rows, 5, &[1.0, 2.0], &[1.0], None)
                .unwrap_err()
                .to_string(),
            rt_len_msg
        );
        assert!(enc
            .encode_same_axis_into(&mut rows, 5, &[1.0, 2.0], &[4.0, 5.0], None, 77)
            .is_err());
        assert!(enc.encode_im(5, vec![1.0, 2.0], vec![1.0], None).is_err());
        assert!(enc.encode_pretrimmed_axis(5, &[1.0, 2.0], 1).is_err());
        assert!(enc.encode_shared_grid_axis(5, &[1.0, 2.0], 1, 77).is_err());
        assert!(enc
            .encode_shared_grid_axis_emit(5, &[1.0, 2.0], 1, 77)
            .is_err());
        let (mut dummy_offs, mut dummy_vals) = (Vec::new(), Vec::new());
        assert!(enc
            .encode_shared_grid_axis_into(5, &[1.0, 2.0], 1, 77, &mut dummy_offs, &mut dummy_vals)
            .is_err());
        assert!(dummy_offs.is_empty() && dummy_vals.is_empty());
        assert_eq!(snap(&rows), before);

        // Next valid row is still row 1 (deduped against row 0), then row 2 hits the seam.
        let want1 = ref_enc
            .encode_im(5, vec![1.0, 2.0], vec![4.0, 0.0], Some(vec![0.8, 0.0]))
            .unwrap();
        assert!(want1.rt.is_empty());
        enc.encode_same_axis_into(
            &mut rows,
            5,
            &[1.0, 2.0],
            &[4.0, 0.0],
            Some(&[0.8, 0.0]),
            77,
        )
        .unwrap();
        let rt1 = &rows.rt_values[rows.rt_offsets[1] as usize..rows.rt_offsets[2] as usize];
        assert_eq!(bits(rt1), bits(&want1.rt));

        // Errors right at the seam (row == 2, rg == 2) leave row and seam intact.
        let before_seam = snap(&rows);
        assert!(enc.encode_im(5, vec![1.0, 2.0], vec![1.0], None).is_err());
        assert!(enc
            .encode_same_axis_into(&mut rows, 5, &[1.0, 2.0], &[1.0, 2.0], Some(&[0.9]), 77)
            .is_err());
        assert!(enc
            .encode_shared_grid_axis_into(5, &[1.0, 2.0], 1, 77, &mut dummy_offs, &mut dummy_vals)
            .is_err());
        assert_eq!(snap(&rows), before_seam);
        let want2 = ref_enc
            .encode_im(5, vec![1.0, 2.0], vec![7.0, 0.0], Some(vec![0.7, 0.0]))
            .unwrap();
        assert_eq!(bits(&want2.rt), bits(&[1.0, 2.0]));
        enc.encode_same_axis_into(
            &mut rows,
            5,
            &[1.0, 2.0],
            &[7.0, 0.0],
            Some(&[0.7, 0.0]),
            77,
        )
        .unwrap();
        let rt2 = &rows.rt_values[rows.rt_offsets[2] as usize..rows.rt_offsets[3] as usize];
        assert_eq!(bits(rt2), bits(&want2.rt));

        // None followed by Some, and empty Some(&[]) followed by None (encode_into).
        let mut enc_no_im = Encoder::new(4);
        let mut no_im = FlatRows::default();
        enc_no_im
            .encode_into(&mut no_im, 1, &[1.0], &[2.0], None)
            .unwrap();
        let s = snap(&no_im);
        assert!(enc_no_im
            .encode_into(&mut no_im, 1, &[1.0], &[2.0], Some(&[0.9]))
            .is_err());
        assert_eq!(snap(&no_im), s);
        enc_no_im
            .encode_into(&mut no_im, 1, &[1.0], &[3.0], None)
            .unwrap();

        let mut enc_empty_im = Encoder::new(4);
        let mut empty_im = FlatRows::default();
        enc_empty_im
            .encode_into(&mut empty_im, 1, &[], &[], Some(&[]))
            .unwrap();
        let s = snap(&empty_im);
        assert!(enc_empty_im
            .encode_into(&mut empty_im, 1, &[1.0], &[2.0], None)
            .is_err());
        assert_eq!(snap(&empty_im), s);

        // push_v1_trace error atomicity.
        let mut v1 = FlatRows::default();
        v1.push_v1_trace(&[1.0, 2.0], &[3.0, 4.0], None).unwrap();
        let s = snap(&v1);
        assert!(v1
            .push_v1_trace(&[1.0, 2.0], &[3.0, 4.0], Some(&[0.9]))
            .is_err());
        assert!(v1
            .push_v1_trace(&[1.0, 2.0], &[3.0, 4.0], Some(&[0.9, 1.0]))
            .is_err());
        assert!(v1.push_v1_trace(&[1.0, 2.0], &[3.0], None).is_err());
        assert_eq!(snap(&v1), s);

        let mut v1_im = FlatRows::default();
        v1_im.push_v1_trace(&[], &[], Some(&[])).unwrap();
        let s = snap(&v1_im);
        assert!(v1_im.push_v1_trace(&[1.0], &[2.0], None).is_err());
        assert!(v1_im
            .push_v1_trace(&[1.0], &[2.0], Some(&[0.9, 1.0]))
            .is_err());
        assert_eq!(snap(&v1_im), s);
    }

    #[test]
    fn empty_flat_rows_and_rewrite_without_optional_mz_columns_match_bytes() {
        for layout in [Layout::V1, Layout::V2] {
            for with_im in [false, true] {
                for with_q1 in [false, true] {
                    for with_mz in [false, true] {
                        let opt = Optional {
                            frag_mz: with_mz,
                            frag_obs_mz: with_mz,
                            im: with_im,
                            q1_class: with_q1,
                        };
                        let nested_p = scratch(&format!(
                            "t3c5_empty_n_{layout:?}_{with_im}_{with_q1}_{with_mz}.parquet"
                        ));
                        let flat_p = scratch(&format!(
                            "t3c5_empty_f_{layout:?}_{with_im}_{with_q1}_{with_mz}.parquet"
                        ));
                        let mut wn = writer(&nested_p, 16, layout);
                        wn.write_cols(Rows::default().into_cols(layout, opt))
                            .unwrap();
                        wn.close().unwrap();
                        let mut wf = writer(&flat_p, 16, layout);
                        wf.write_cols(FlatRows::default().into_cols(layout, opt))
                            .unwrap();
                        wf.close().unwrap();
                        assert_eq!(
                            std::fs::read(&flat_p).unwrap(),
                            std::fs::read(&nested_p).unwrap(),
                            "empty layout={layout:?} im={with_im} q1={with_q1} mz={with_mz}"
                        );
                    }
                }
            }
        }

        // Source table without frag_mz or frag_obs_mz round-trips through rewrite cleanly.
        let no_mz = Optional {
            frag_mz: false,
            frag_obs_mz: false,
            im: false,
            q1_class: false,
        };
        let fixture = rows_fixture();
        let src = scratch("t3c5_nomz_v1.parquet");
        let mut flat = FlatRows::with_capacity(fixture.len(), Layout::V1, no_mz);
        for (i, (cid, rt, it)) in fixture.iter().enumerate() {
            flat.cid.push(*cid);
            flat.name.push(format!("b{i}"));
            flat.predicted_intensity.push(0.5 + i as f32);
            flat.push_v1_trace(rt, it, None).unwrap();
        }
        let expected_trace_bytes = (flat.rt_offsets.len() + flat.int_offsets.len())
            * std::mem::size_of::<i64>()
            + (flat.rt_values.len() + flat.int_values.len()) * std::mem::size_of::<f32>();
        let expected_uncompressed = expected_trace_bytes
            + flat.cid.len() * std::mem::size_of::<u32>()
            + flat.predicted_intensity.len() * std::mem::size_of::<f32>()
            + flat.name.len() * std::mem::size_of::<i32>()
            + flat.name.iter().map(String::len).sum::<usize>();
        assert_eq!(flat.trace_bytes(), expected_trace_bytes);
        assert_eq!(flat.uncompressed_bytes(), expected_uncompressed);

        let mut w = writer(&src, 16, Layout::V1);
        w.write_cols(flat.into_cols(Layout::V1, no_mz)).unwrap();
        w.close().unwrap();

        for rg in [3usize, 64] {
            let v2 = scratch(&format!("t3c5_nomz_v2_{rg}.parquet"));
            let back = scratch(&format!("t3c5_nomz_back_{rg}.parquet"));
            assert_eq!(
                rewrite(&src, &v2, Layout::V2, rg).unwrap(),
                fixture.len() as u64
            );
            let tf = TableFile::open(&v2).unwrap();
            assert_eq!(Optional::of(&tf), no_mz);
            assert_eq!(Layout::of(&tf).unwrap(), Layout::V2);
            rewrite(&v2, &back, Layout::V1, 64).unwrap();
            let tf_back = TableFile::open(&back).unwrap();
            assert_eq!(Optional::of(&tf_back), no_mz);
            let mut got = Vec::new();
            for_each_row(&tf_back, |r| {
                assert!(r.frag_mz.is_none() && r.frag_obs_mz.is_none());
                got.push((
                    r.cid,
                    r.name.to_string(),
                    r.predicted_intensity.to_bits(),
                    bits(r.rt),
                    bits(r.intensity),
                ));
                Ok(())
            })
            .unwrap();
            for (i, (cid, rt, it)) in fixture.iter().enumerate() {
                assert_eq!(
                    got[i],
                    (
                        *cid,
                        format!("b{i}"),
                        (0.5 + i as f32).to_bits(),
                        bits(rt),
                        bits(it)
                    ),
                    "row {i} rg={rg}"
                );
            }
        }
    }

    #[test]
    fn row_groups_in_flight_budget_and_estimate_matrix() {
        assert_eq!(ROW_GROUP_ROWS, 1 << 16);
        assert_eq!(ROW_GROUPS_IN_FLIGHT, 16);
        assert_eq!(WRITER_IN_FLIGHT_MAX_GROUPS, 8);
        assert_eq!(WRITER_IN_FLIGHT_TARGET_BYTES, 512 << 20);
        assert_eq!(DEFAULT_ROW_GROUP_EST_BYTES, 32 << 20);

        let opt_4d = Optional {
            im: true,
            ..Optional::ALL
        };
        let opt_q1 = Optional {
            q1_class: true,
            ..Optional::ALL
        };
        let opt_minimal = Optional {
            frag_mz: false,
            frag_obs_mz: false,
            im: false,
            q1_class: false,
        };
        assert_eq!(
            estimate_row_group_bytes(ROW_GROUP_ROWS, 60, 60, Layout::V1, Optional::ALL),
            34_865_152
        );
        assert_eq!(
            estimate_row_group_bytes(ROW_GROUP_ROWS, 6, 26, Layout::V2, Optional::ALL),
            12_320_768
        );
        assert_eq!(
            estimate_row_group_bytes(ROW_GROUP_ROWS, 6, 26, Layout::V2, opt_4d),
            19_660_800
        );
        assert_eq!(
            estimate_row_group_bytes(ROW_GROUP_ROWS, 54, 108, Layout::V2, Optional::ALL),
            46_399_488
        );
        assert_eq!(
            estimate_row_group_bytes(ROW_GROUP_ROWS, 20, 200, Layout::V2, opt_4d),
            114_556_928
        );
        assert_eq!(
            estimate_row_group_bytes(ROW_GROUP_ROWS, 54, 540, Layout::V2, Optional::ALL),
            159_645_696
        );
        assert_eq!(
            estimate_row_group_bytes(ROW_GROUP_ROWS, 40, 400, Layout::V2, opt_4d),
            224_657_408
        );
        assert_eq!(
            estimate_row_group_bytes(ROW_GROUP_ROWS, 540, 540, Layout::V1, Optional::ALL),
            286_523_392
        );
        assert_eq!(
            estimate_row_group_bytes(ROW_GROUP_ROWS, 60, 60, Layout::V1, opt_q1),
            34_865_152 + ROW_GROUP_ROWS * std::mem::size_of::<f32>()
        );
        assert_eq!(
            estimate_row_group_bytes(ROW_GROUP_ROWS, 60, 60, Layout::V1, opt_minimal),
            34_865_152 - ROW_GROUP_ROWS * 2 * std::mem::size_of::<f64>()
        );
        assert_eq!(
            estimate_row_group_bytes(0, 100, 100, Layout::V2, Optional::ALL),
            0
        );
        assert_eq!(
            estimate_row_group_bytes(
                usize::MAX,
                usize::MAX,
                usize::MAX,
                Layout::V2,
                Optional {
                    frag_mz: true,
                    frag_obs_mz: true,
                    im: true,
                    q1_class: true,
                },
            ),
            usize::MAX
        );

        let chains = [0usize, 1, 2, 4, 8, 16];
        let matrix: [(usize, [usize; 6]); 9] = [
            (0, [8, 8, 8, 4, 2, 1]),
            ((114 * (1 << 20)) / 10, [8, 8, 8, 8, 5, 2]),
            ((184 * (1 << 20)) / 10, [8, 8, 8, 6, 3, 1]),
            (20 << 20, [8, 8, 8, 6, 3, 1]),
            (44 << 20, [8, 8, 5, 2, 1, 1]),
            (109 << 20, [4, 4, 2, 1, 1, 1]),
            (152 << 20, [3, 3, 1, 1, 1, 1]),
            (214 << 20, [2, 2, 1, 1, 1, 1]),
            (273 << 20, [1, 1, 1, 1, 1, 1]),
        ];
        for (est_rg_bytes, want_at_8) in matrix {
            for threads in [0usize, 1, 4, 8, 16] {
                let cap = threads.clamp(1, WRITER_IN_FLIGHT_MAX_GROUPS);
                for (c, &want8) in chains.iter().zip(&want_at_8) {
                    let got = row_groups_in_flight_for_bytes(est_rg_bytes, threads, *c);
                    assert_eq!(
                        got,
                        want8.min(cap),
                        "rg={est_rg_bytes} threads={threads} chains={c}"
                    );
                    assert_eq!(
                        row_groups_in_flight_for_budget(est_rg_bytes, 0, threads, *c),
                        1,
                        "target=0 rg={est_rg_bytes} threads={threads} chains={c}"
                    );
                }
            }
        }
        assert_eq!(
            row_groups_in_flight_for_budget(20 << 20, 128 << 20, 8, 1),
            6
        );
        assert_eq!(
            row_groups_in_flight_for_budget(20 << 20, 128 << 20, 8, 2),
            3
        );
        assert_eq!(
            row_groups_in_flight_for_budget(20 << 20, 128 << 20, 8, 4),
            1
        );
    }
}
