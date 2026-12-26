//! Parallel parquet column encoding (docs/03_io_layer.md, "Parallel column codec").
//!
//! parquet-rs's [`ArrowWriter`] encodes one row group's columns one after another on the
//! calling thread: dictionary interning, statistics, page assembly and snappy for every leaf
//! of every batch. On a wide artifact that is the whole write. The streamed rescore handoff
//! of the six-run HYE pool spent about 26 s of one core there, and an immunopeptidomics
//! handoff about 26 minutes; the features writer thread encodes all ~398 columns alone.
//!
//! Columns are independent inside a row group, so `ColumnEncoder` encodes them
//! concurrently and appends the finished column chunks in schema order. It is built from the
//! same parts [`ArrowWriter`] uses (`into_serialized_writer`, then one
//! [`ArrowColumnWriter`] per leaf from the [`ArrowRowGroupWriterFactory`]) and feeds every
//! column writer exactly the leaf slices the serial writer would feed it, in the same order,
//! so the file is the serial writer's file byte for byte:
//!
//! * a batch is split at the row-group cap where `ArrowWriter::write` splits it, and an
//!   empty batch is skipped as it skips one;
//! * each column writer receives one `write` per (split) batch, so the encoder's 1,024-value
//!   mini-batches and therefore its page boundaries fall where they fell;
//! * the `ARROW:schema` key-value metadata is added by `ArrowWriter::try_new` itself before
//!   the serialized writer is taken from it.
//!
//! `the_parallel_encoder_writes_the_serial_writers_bytes` pins all three.
//!
//! The work runs on a DEDICATED rayon pool, never on the global one: a writer called from
//! a global worker that queued its columns on the global pool and waited for them could wait
//! forever at `--threads 1`. Workers of the codec pool itself carry a thread-local marker
//! (`IN_CODEC_POOL`) and always fall back to serial execution, so the wait-for graph is
//! strictly acyclic (callers -> codec workers only). Workers of an external rayon pool (such
//! as `map_pooled` chain pools) dispatch via `Claim::run`, which uses `pool.spawn` plus a
//! blocking `sync_channel(1)` wait rather than `pool.install`: rayon's `in_worker_cross`
//! path otherwise steals jobs from the caller's own pool while waiting, which could
//! self-deadlock on a mutex held across a Parquet read or write. Plain OS threads use
//! `pool.install` (`in_worker_cold`: pure condvar park, zero stealing). The codec pool's
//! jobs never wait on anything but their own column.
//!
//! The pool is shared by every plain-thread writer and decoder of the process, so it counts
//! the callers inside it. When as many callers are waiting on it as it has threads, the
//! next caller encodes (or decodes) on its own thread instead of queueing behind them
//! (`claim`). Without that, more than eight concurrent writers (one extract chromatogram
//! writer per band in flight under `groups.parallel`, plus features and compete writers)
//! would share eight codec threads where they used to have one core each, and a band's
//! candidate loop would stall on its writer's channel. Both paths write the same bytes.
//!
//! **Row groups in flight** (`ColumnEncoder::with_row_groups_in_flight`). A writer with
//! few, large columns (extract's 4D chromatograms: a handful of list columns) gains little
//! from encoding the columns of one row group concurrently, and its one writer thread then
//! bounds the stage. Such a writer may instead hold each full row group and encode it as
//! one job on the codec pool while the next fills, appending the finished groups in order.
//! Each column writer still receives exactly the leaf slices the serial writer would give
//! it, in the same order, so the file is the same bytes. The groups in flight are bounded by
//! the codec pool: never more than it has threads, and none without a pool (`--threads 1`,
//! `MUMDIA_PARQUET_THREADS` 0 or 1), so the setting adds no thread of its own. A writer
//! called from inside the codec pool encodes each group on its own thread, as above.

use std::cell::Cell;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use anyhow::{anyhow, Context, Result};
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_writer::{
    compute_leaves, ArrowColumnChunk, ArrowColumnWriter, ArrowRowGroupWriterFactory,
};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use rayon::prelude::*;

/// The codec pool's size when neither `MUMDIA_PARQUET_THREADS` nor [`set_codec_threads`]
/// says otherwise on machines with up to `2 * DEFAULT_CODEC_THREADS` cores. Larger machines
/// scale at `cores / 2` up to [`MAX_CODEC_THREADS`].
pub const DEFAULT_CODEC_THREADS: usize = 8;

/// Upper bound on automatic codec-pool sizing for wide multi-core hosts.
pub const MAX_CODEC_THREADS: usize = 16;

const IN_FLIGHT_BYTES_PER_THREAD: usize = 128 << 20; // 128 MiB per codec thread
const MAX_IN_FLIGHT_BYTES_CAP: usize = 1 << 30; // 1 GiB process-wide cap

fn default_max_in_flight_bytes(threads: usize) -> usize {
    threads
        .saturating_mul(IN_FLIGHT_BYTES_PER_THREAD)
        .clamp(IN_FLIGHT_BYTES_PER_THREAD, MAX_IN_FLIGHT_BYTES_CAP)
}

fn codec_threads_for_budget(ceiling: usize) -> usize {
    if ceiling <= 1 {
        return 1;
    }
    if ceiling <= 2 * DEFAULT_CODEC_THREADS {
        ceiling.min(DEFAULT_CODEC_THREADS)
    } else {
        (ceiling / 2).min(MAX_CODEC_THREADS)
    }
}

thread_local! {
    /// `true` exclusively on worker threads owned by any [`CodecPool`].
    static IN_CODEC_POOL: Cell<bool> = const { Cell::new(false) };
}

/// Whether the calling thread is a worker of a [`CodecPool`].
pub(crate) fn in_codec_pool() -> bool {
    IN_CODEC_POOL.with(Cell::get)
}

/// Set by the CLI from `--threads` before any artifact is written; 0 means unset.
static REQUESTED: AtomicUsize = AtomicUsize::new(0);

static POOL: OnceLock<Option<Arc<CodecPool>>> = OnceLock::new();

/// A rayon pool for column jobs, with CPU and byte admission control shared by all callers.
pub(crate) struct CodecPool {
    pub(crate) pool: rayon::ThreadPool,
    /// Active turns across BOTH synchronous [`Claim`]s and asynchronous
    /// `ColumnEncoder::submit` jobs (`CallerPermit`).
    callers: AtomicUsize,
    /// Total estimated Arrow bytes across all `ColumnEncoder::submit` jobs
    /// currently in flight (encoding or awaiting append) on this pool.
    in_flight_bytes: AtomicUsize,
    /// Hard process-wide cap on `in_flight_bytes`.
    max_in_flight_bytes: usize,
}

impl CodecPool {
    /// A codec pool of `threads` threads named `mumdia-codec-{i}`.
    pub(crate) fn new(threads: usize) -> Result<Arc<CodecPool>> {
        Self::with_max_in_flight_bytes(threads, default_max_in_flight_bytes(threads))
    }

    /// A codec pool of `threads` threads with an explicit byte budget for in-flight
    /// asynchronous row-group encodes.
    pub(crate) fn with_max_in_flight_bytes(
        threads: usize,
        max_in_flight_bytes: usize,
    ) -> Result<Arc<CodecPool>> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("mumdia-codec-{i}"))
            .start_handler(|_| IN_CODEC_POOL.with(|c| c.set(true)))
            .exit_handler(|_| IN_CODEC_POOL.with(|c| c.set(false)))
            .build()
            .map_err(|e| anyhow!("building the parquet codec pool: {e}"))?;
        Ok(Arc::new(CodecPool {
            pool,
            callers: AtomicUsize::new(0),
            in_flight_bytes: AtomicUsize::new(0),
            max_in_flight_bytes,
        }))
    }

    /// Threads of the pool.
    pub(crate) fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }

    fn try_acquire_async(
        self: &Arc<Self>,
        bytes: usize,
    ) -> Option<(CallerPermit, Arc<BytesPermit>)> {
        let limit = self.threads();
        self.callers
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < limit).then_some(n + 1)
            })
            .ok()?;
        let caller = CallerPermit(Arc::clone(self));
        let reserve = bytes.max(1);
        let max_bytes = self.max_in_flight_bytes;
        if self
            .in_flight_bytes
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                cur.checked_add(reserve).filter(|&next| next <= max_bytes)
            })
            .is_err()
        {
            // `caller` drops here, atomically rolling back `callers`.
            return None;
        }
        let bytes_permit = Arc::new(BytesPermit {
            pool: Arc::clone(self),
            bytes: reserve,
        });
        Some((caller, bytes_permit))
    }
}

struct CallerPermit(Arc<CodecPool>);

impl Drop for CallerPermit {
    fn drop(&mut self) {
        self.0.callers.fetch_sub(1, Ordering::AcqRel);
    }
}

struct BytesPermit {
    pool: Arc<CodecPool>,
    bytes: usize,
}

impl Drop for BytesPermit {
    fn drop(&mut self) {
        self.pool
            .in_flight_bytes
            .fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// One caller's turn on a [`CodecPool`]; releases its place when dropped.
pub(crate) struct Claim<'a>(&'a CodecPool);

impl Claim<'_> {
    /// Run `op` on the pool and wait for it. Only for plain OS threads (where `install`
    /// parks on `LockLatch` without work-stealing).
    pub(crate) fn install<R: Send>(&self, op: impl FnOnce() -> R + Send) -> R {
        self.0.pool.install(op)
    }

    /// Run `op` on the codec pool and wait for it WITHOUT stealing jobs from the
    /// caller's own rayon pool.
    ///
    /// Plain OS threads use `pool.install` (`in_worker_cold`: pure condvar park, zero
    /// allocation). Workers of an external rayon pool (e.g. `map_pooled` chain pools)
    /// dispatch via `pool.spawn` + `sync_channel(1)` and park on `rx.recv()`, avoiding
    /// rayon's `in_worker_cross` work-stealing completely. Panics propagate via
    /// `resume_unwind`.
    pub(crate) fn run<R: Send + 'static>(&self, op: impl FnOnce() -> R + Send + 'static) -> R {
        if rayon::current_thread_index().is_none() {
            return self.0.pool.install(op);
        }
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        self.0.pool.spawn(move || {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(op));
            let _ = tx.send(res);
        });
        match rx.recv() {
            Ok(Ok(v)) => v,
            Ok(Err(payload)) => std::panic::resume_unwind(payload),
            Err(_) => panic!("parquet codec pool worker exited before returning a result"),
        }
    }
}

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        self.0.callers.fetch_sub(1, Ordering::AcqRel);
    }
}

/// A turn on `pool` for the calling thread, or `None` when the caller should do the work on
/// its own thread: always from inside a [`CodecPool`] worker (avoiding re-entrant deadlock),
/// for 1-thread pools, and when as many callers already hold permits on the pool as it has
/// threads, so that concurrent writers beyond the pool's size keep one core each instead of
/// queueing (module docs).
pub(crate) fn claim(pool: &Option<Arc<CodecPool>>) -> Option<Claim<'_>> {
    let pool = pool.as_deref()?;
    if in_codec_pool() || pool.threads() <= 1 {
        return None;
    }
    let limit = pool.threads();
    pool.callers
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
            (n < limit).then_some(n + 1)
        })
        .ok()?;
    Some(Claim(pool))
}

/// Size the codec pool from `--threads`: at most `threads` codec threads, and none (the
/// serial path) at `--threads 1`. Call it before the first artifact is written; the pool is
/// built once, on first use, and a later call changes nothing.
pub fn set_codec_threads(threads: usize) {
    REQUESTED.store(threads.max(1), Ordering::Relaxed);
}

/// The number of threads the codec pool has or will have; 1 means columns are encoded on
/// the calling thread. `MUMDIA_PARQUET_THREADS` wins (0 and 1 both mean serial), then
/// [`set_codec_threads`] scaled via `codec_threads_for_budget` (up to
/// [`DEFAULT_CODEC_THREADS`] through 16 cores and `ceiling / 2` up to [`MAX_CODEC_THREADS`]
/// above that), then the machine's parallelism under the same rule.
pub fn codec_threads() -> usize {
    if let Some(n) = std::env::var("MUMDIA_PARQUET_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
    {
        return n.max(1);
    }
    let requested = REQUESTED.load(Ordering::Relaxed);
    let ceiling = if requested > 0 {
        requested
    } else {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    };
    codec_threads_for_budget(ceiling)
}

/// The process-wide codec pool, or `None` when the codec runs serially.
pub(crate) fn codec_pool() -> Option<Arc<CodecPool>> {
    POOL.get_or_init(|| {
        let n = codec_threads();
        if n <= 1 {
            return None;
        }
        match CodecPool::new(n) {
            Ok(p) => Some(p),
            Err(e) => {
                tracing::warn!(error = %format!("{e:#}"), "parquet codec pool unavailable; encoding serially");
                None
            }
        }
    })
    .clone()
}

/// One row group being encoded: the column writers of each root field, in schema order.
/// With row groups in flight ([`ColumnEncoder::with_row_groups_in_flight`]) the writers are
/// fed only when the group is full, as one codec-pool job, from the (split) batches held
/// here.
struct RowGroup {
    roots: Vec<Vec<ArrowColumnWriter>>,
    rows: usize,
    batches: Vec<RecordBatch>,
}

impl RowGroup {
    fn memory_bytes(&self) -> usize {
        self.batches
            .iter()
            .map(RecordBatch::get_array_memory_size)
            .sum()
    }
}

/// A full row group being encoded as one codec-pool job: its column chunks in schema order,
/// sent back when the job is done, plus the shared byte-budget permit held until both the
/// worker drops the uncompressed `RowGroup` and the writer appends/drops the chunks.
struct InFlight {
    rx: std::sync::mpsc::Receiver<Result<Vec<ArrowColumnChunk>>>,
    _bytes: Arc<BytesPermit>,
}

/// Encode one root field's Arrow array into its leaf column writers.
fn encode_root(
    field: &arrow::datatypes::Field,
    col: &arrow::array::ArrayRef,
    writers: &mut [ArrowColumnWriter],
) -> Result<()> {
    let leaves = compute_leaves(field, col)?;
    if leaves.len() != writers.len() {
        return Err(anyhow!(
            "column '{}' has {} parquet leaves, the writer {}",
            field.name(),
            leaves.len(),
            writers.len()
        ));
    }
    for (w, leaf) in writers.iter_mut().zip(&leaves) {
        w.write(leaf)?;
    }
    Ok(())
}

/// Encode a held row group: transpose column `ArrayRef`s out of `batches` (dropping
/// `batches` immediately), then per root feed & drop each column array and close that
/// root's writers immediately before moving to the next root.
fn encode_held(schema: &SchemaRef, rg: RowGroup) -> Result<Vec<ArrowColumnChunk>> {
    let RowGroup { roots, batches, .. } = rg;
    let n_roots = roots.len();
    let mut cols_by_root: Vec<Vec<arrow::array::ArrayRef>> = (0..n_roots)
        .map(|_| Vec::with_capacity(batches.len()))
        .collect();
    for batch in batches {
        for (i, col) in batch.columns().iter().enumerate() {
            cols_by_root[i].push(Arc::clone(col));
        }
        // `batch` drops here; `cols_by_root[i]` now owns column `i`'s Arcs.
    }
    let mut out = Vec::with_capacity(roots.iter().map(Vec::len).sum());
    for (i, (mut writers, col_arrays)) in roots.into_iter().zip(cols_by_root).enumerate() {
        let field = schema.field(i);
        for col in col_arrays {
            encode_root(field, &col, &mut writers)?;
            // `col` drops here, releasing uncompressed memory column-by-column.
        }
        // Close this root's writers immediately so page/dictionary buffers free
        // before the next root starts encoding.
        for w in writers {
            out.push(w.close().map_err(anyhow::Error::from)?);
        }
    }
    Ok(out)
}

/// Copy only live elements of a sliced batch into fresh buffers so holding it across a
/// row-group boundary never pins the parent batch's backing arrays. Passing two batches
/// bypasses `arrow_select::concat`'s single-batch no-op slice fast path.
fn compact_batch(schema: &SchemaRef, batch: &RecordBatch) -> Result<RecordBatch> {
    let empty = RecordBatch::new_empty(schema.clone());
    arrow::compute::concat_batches(schema, [batch, &empty])
        .context("compacting a sliced record batch")
}

/// A parquet writer that encodes a row group's columns concurrently and writes the file the
/// serial [`ArrowWriter`] writes, byte for byte (module docs).
///
/// Only the row-count row-group cap is supported; a byte cap or content-defined chunking
/// would split rows on measured sizes, and no writer in this crate sets either. The
/// constructor refuses them rather than writing a different file.
pub(crate) struct ColumnEncoder<W: Write + Send> {
    file: SerializedFileWriter<W>,
    factory: ArrowRowGroupWriterFactory,
    schema: SchemaRef,
    /// Parquet leaves under each root field, in schema order.
    leaves_per_root: Vec<usize>,
    max_rows: Option<usize>,
    in_progress: Option<RowGroup>,
    pool: Option<Arc<CodecPool>>,
    /// Full row groups encoded at once as codec-pool jobs; 1 (the default) encodes each
    /// batch as it arrives.
    in_flight: usize,
    /// The row groups in flight, oldest first; appended to the file in this order.
    pending: std::collections::VecDeque<InFlight>,
    /// Index of the next row group to open (appended plus in flight). In the serial path it
    /// equals the number of row groups appended, which is what the factory was given.
    next_index: usize,
}

impl<W: Write + Send> ColumnEncoder<W> {
    /// An encoder on `sink` for `schema` under `props`, with the columns of a row group
    /// encoded on `pool` (serially when `None`, from inside a rayon pool, or while the pool
    /// is saturated: [`claim`]).
    pub(crate) fn try_new(
        sink: W,
        schema: SchemaRef,
        props: WriterProperties,
        pool: Option<Arc<CodecPool>>,
    ) -> Result<ColumnEncoder<W>> {
        if props.max_row_group_bytes().is_some() || props.content_defined_chunking().is_some() {
            return Err(anyhow!(
                "ColumnEncoder supports a row-count row-group cap only, not a byte cap or \
                 content-defined chunking"
            ));
        }
        let max_rows = props.max_row_group_row_count();
        // A cap of no rows holds no row, so no batch could ever be written under it.
        if max_rows == Some(0) {
            return Err(anyhow!(
                "ColumnEncoder: a row-group cap of 0 rows cannot hold a row"
            ));
        }
        // `try_new` adds the ARROW:schema metadata to the properties the file writer is
        // built with, which is the one part of the serial writer this could get wrong.
        let (file, factory) =
            ArrowWriter::try_new(sink, schema.clone(), Some(props))?.into_serialized_writer()?;
        let descr = file.schema_descr();
        let mut leaves_per_root = vec![0usize; schema.fields().len()];
        for c in 0..descr.num_columns() {
            let root = descr.get_column_root_idx(c);
            *leaves_per_root
                .get_mut(root)
                .ok_or_else(|| anyhow!("parquet leaf {c} has no arrow root field"))? += 1;
        }
        Ok(ColumnEncoder {
            file,
            factory,
            schema,
            leaves_per_root,
            max_rows,
            in_progress: None,
            pool,
            in_flight: 1,
            pending: std::collections::VecDeque::new(),
            next_index: 0,
        })
    }

    /// Encode up to `n` full row groups at once, each as one job on the codec pool, and
    /// append them in order (module docs). Bounded by the pool: at most its thread count,
    /// and 1, the default behaviour, without a pool or without a row-group cap. The file is
    /// the same bytes at every setting.
    pub(crate) fn with_row_groups_in_flight(mut self, n: usize) -> ColumnEncoder<W> {
        let bound = self.pool.as_ref().map_or(1, |p| p.threads());
        self.in_flight = if self.max_rows.is_some() {
            n.clamp(1, bound.max(1))
        } else {
            1
        };
        self
    }

    /// The row groups this encoder holds in flight at most (1: none).
    #[cfg(test)]
    pub(crate) fn row_groups_in_flight(&self) -> usize {
        self.in_flight
    }

    /// Encode `batch`, splitting it at the row-group cap exactly where
    /// `ArrowWriter::write` splits it.
    ///
    /// The split is a loop: it used to be a call of this function on the first part and
    /// another on the rest, so a batch of many row groups went that many calls deep.
    pub(crate) fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        let mut rest = batch.clone();
        let mut sliced = false;
        loop {
            let buffered = self.in_progress.as_ref().map_or(0, |rg| rg.rows);
            match self.max_rows {
                Some(max) if buffered + rest.num_rows() > max => {
                    // `buffered < max`: a full group is closed by the write that filled it.
                    let to_write = max - buffered;
                    self.write_part(&rest.slice(0, to_write), true)?;
                    rest = rest.slice(to_write, rest.num_rows() - to_write);
                    sliced = true;
                }
                _ => return self.write_part(&rest, sliced),
            }
        }
    }

    /// Encode a batch that fits the row group in progress (or opens one).
    fn write_part(&mut self, batch: &RecordBatch, sliced: bool) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        if batch.num_columns() != self.schema.fields().len() {
            return Err(anyhow!(
                "batch has {} columns, the writer's schema {}",
                batch.num_columns(),
                self.schema.fields().len()
            ));
        }
        if self.in_progress.is_none() {
            let index = self.next_index;
            self.next_index += 1;
            let mut flat = self.factory.create_column_writers(index)?.into_iter();
            let roots = self
                .leaves_per_root
                .iter()
                .map(|&n| flat.by_ref().take(n).collect())
                .collect();
            self.in_progress = Some(RowGroup {
                roots,
                rows: 0,
                batches: Vec::new(),
            });
        }
        let should_flush = {
            let rg = self.in_progress.as_mut().expect("row group opened above");
            rg.rows += batch.num_rows();
            if self.in_flight > 1 {
                // Held until the group is full, then encoded as one codec-pool job (`submit`).
                let held = if sliced {
                    compact_batch(&self.schema, batch)?
                } else {
                    batch.clone()
                };
                rg.batches.push(held);
                let full = self.max_rows.is_some_and(|max| rg.rows >= max);
                if full {
                    self.submit()?;
                }
                return Ok(());
            }
            self.max_rows.is_some_and(|max| rg.rows >= max)
        };
        let mut rg = self.in_progress.take().expect("row group opened above");
        let res = {
            // The turn is released before `flush`, which takes its own.
            let turn = if rg.roots.len() > 1 {
                claim(&self.pool)
            } else {
                None
            };
            match turn {
                Some(turn) => {
                    let schema = self.schema.clone();
                    let batch_owned = batch.clone();
                    let (returned_rg, res) = turn.run(move || {
                        let res =
                            rg.roots
                                .par_iter_mut()
                                .enumerate()
                                .try_for_each(|(i, writers)| {
                                    encode_root(schema.field(i), batch_owned.column(i), writers)
                                });
                        (rg, res)
                    });
                    rg = returned_rg;
                    res
                }
                None => {
                    let fields = self.schema.fields();
                    let columns = batch.columns();
                    rg.roots
                        .iter_mut()
                        .enumerate()
                        .try_for_each(|(i, writers)| {
                            encode_root(fields[i].as_ref(), &columns[i], writers)
                        })
                }
            }
        };
        self.in_progress = Some(rg);
        res?;
        if should_flush {
            self.flush()?;
        }
        Ok(())
    }

    /// Start encoding the in-progress row group as one codec-pool job under shared CPU and
    /// byte budgets, keeping `pending.len() + usize::from(in_progress.is_some()) <= in_flight`
    /// at every point in time. From inside the codec pool (or when a single RG exceeds the
    /// byte budget), drains older pending groups and encodes synchronously to preserve order.
    fn submit(&mut self) -> Result<()> {
        let Some(rg) = self.in_progress.take() else {
            return Ok(());
        };
        let rg_bytes = rg.memory_bytes();
        let can_async = self
            .pool
            .as_ref()
            .filter(|p| p.threads() > 1 && !in_codec_pool())
            .cloned();

        let permit = match can_async.as_ref() {
            Some(pool) => {
                let mut acquired = pool.try_acquire_async(rg_bytes);
                // If CPU or byte budget is full while we hold older in-flight RGs, drain
                // our oldest RG one at a time (freeing its BytesPermit and allowing its
                // CallerPermit to clear) before deciding whether to fall back to serial.
                while acquired.is_none() && !self.pending.is_empty() {
                    self.append_oldest()?;
                    acquired = pool.try_acquire_async(rg_bytes);
                }
                acquired
            }
            None => None,
        };

        match (can_async, permit) {
            (Some(pool), Some((caller_permit, bytes_permit))) => {
                let schema = self.schema.clone();
                let (tx, rx) = std::sync::mpsc::sync_channel(1);
                let worker_bytes = Arc::clone(&bytes_permit);
                pool.pool.spawn(move || {
                    // A panic inside a pool job would abort the process; it is returned as the
                    // group's error instead, and surfaces where the group is appended.
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        encode_held(&schema, rg)
                    }))
                    .unwrap_or_else(|_| Err(anyhow!("parquet row-group encoder panicked")));
                    // Release the CPU slot and worker byte-permit ref before waking the
                    // receiver so permits are settled the moment `rx.recv()` returns.
                    drop(worker_bytes);
                    drop(caller_permit);
                    // The receiver is gone only when the writer was dropped unclosed.
                    let _ = tx.send(r);
                });
                self.pending.push_back(InFlight {
                    rx,
                    _bytes: bytes_permit,
                });
                // Induction invariant: leave `pending.len() <= in_flight - 1` on return,
                // so `pending.len() + usize::from(in_progress.is_some()) <= in_flight`
                // holds at every point in time (never `in_flight + 1` or `in_flight + 2`).
                while self.pending.len() >= self.in_flight {
                    self.append_oldest()?;
                }
            }
            _ => {
                // Preserve strict RG order: drain any older pending RGs first (needed when
                // `can_async` was `None`), then encode and append this RG synchronously.
                while !self.pending.is_empty() {
                    self.append_oldest()?;
                }
                let chunks = encode_held(&self.schema, rg)?;
                self.append_chunks(chunks)?;
            }
        }
        Ok(())
    }

    fn append_chunks(&mut self, chunks: Vec<ArrowColumnChunk>) -> Result<()> {
        let mut out = self.file.next_row_group()?;
        for chunk in chunks {
            chunk.append_to_row_group(&mut out)?;
        }
        out.close()?;
        Ok(())
    }

    /// Wait for the oldest row group in flight and append it.
    fn append_oldest(&mut self) -> Result<()> {
        let Some(InFlight { rx, _bytes }) = self.pending.pop_front() else {
            return Ok(());
        };
        let chunks = rx
            .recv()
            .map_err(|_| anyhow!("parquet row-group encoder job ended without a result"))??;
        self.append_chunks(chunks)?;
        drop(_bytes);
        Ok(())
    }

    /// Close the in-progress row group and append its column chunks in schema order.
    fn flush(&mut self) -> Result<()> {
        if self.in_flight > 1 {
            self.submit()?;
            while !self.pending.is_empty() {
                self.append_oldest()?;
            }
            return Ok(());
        }
        let Some(rg) = self.in_progress.take() else {
            return Ok(());
        };
        let close = |writers: Vec<ArrowColumnWriter>| -> Result<Vec<ArrowColumnChunk>> {
            writers
                .into_iter()
                .map(|w| w.close().map_err(anyhow::Error::from))
                .collect()
        };
        let turn = if rg.roots.len() > 1 {
            claim(&self.pool)
        } else {
            None
        };
        let chunks: Vec<Vec<ArrowColumnChunk>> = match turn {
            Some(turn) => {
                let roots = rg.roots;
                turn.run(move || roots.into_par_iter().map(close).collect::<Result<Vec<_>>>())?
            }
            None => rg.roots.into_iter().map(close).collect::<Result<_>>()?,
        };
        let mut out = self.file.next_row_group()?;
        for chunk in chunks.into_iter().flatten() {
            chunk.append_to_row_group(&mut out)?;
        }
        out.close()?;
        Ok(())
    }

    /// Flush the last row group, write the footer and hand back the sink.
    pub(crate) fn into_inner(mut self) -> Result<W> {
        self.flush()?;
        self.file.into_inner().context("writing the parquet footer")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{
        ArrayRef, Float32Array, Float64Array, Int32Array, LargeListArray, ListArray, StringArray,
    };
    use arrow::datatypes::{DataType, Field, Float32Type, Schema};
    use parquet::basic::Compression;
    use parquet::file::properties::EnabledStatistics;
    use parquet::schema::types::ColumnPath;

    /// A table with every shape the engine writes: required and nullable scalars of each
    /// width, a low-cardinality float, strings, and List and LargeList float columns with
    /// empty and null rows.
    fn batch(first: usize, n: usize) -> RecordBatch {
        let rows = first..first + n;
        let schema = Arc::new(Schema::new(vec![
            Field::new("candidate_id", DataType::Int32, false),
            Field::new("mz", DataType::Float64, false),
            Field::new("irt", DataType::Float32, true),
            Field::new("flag", DataType::Float64, false),
            Field::new("peptidoform", DataType::Utf8, false),
            Field::new(
                "rt",
                DataType::List(Arc::new(Field::new("item", DataType::Float32, true))),
                true,
            ),
            Field::new(
                "intensity",
                DataType::LargeList(Arc::new(Field::new("item", DataType::Float32, true))),
                false,
            ),
        ]));
        let list = |r: usize| -> Option<Vec<Option<f32>>> {
            match r % 7 {
                0 => Some(Vec::new()),
                3 => None,
                k => Some((0..k).map(|j| Some((r * 3 + j) as f32 * 0.25)).collect()),
            }
        };
        let cols: Vec<ArrayRef> = vec![
            Arc::new(Int32Array::from_iter_values(
                rows.clone().map(|r| (r / 3) as i32),
            )),
            Arc::new(Float64Array::from_iter_values(
                rows.clone().map(|r| r as f64 * 1.000_7),
            )),
            Arc::new(Float32Array::from_iter(
                rows.clone()
                    .map(|r| (r % 11 != 0).then_some(r as f32 * 0.5)),
            )),
            Arc::new(Float64Array::from_iter_values(
                rows.clone().map(|r| (r % 2) as f64),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.clone().map(|r| format!("PEP{}K", r % 97)),
            )),
            Arc::new(ListArray::from_iter_primitive::<Float32Type, _, _>(
                rows.clone().map(list),
            )),
            Arc::new(LargeListArray::from_iter_primitive::<Float32Type, _, _>(
                rows.clone().map(|r| Some(list(r).unwrap_or_default())),
            )),
        ];
        RecordBatch::try_new(schema, cols).unwrap()
    }

    fn props(cap: Option<usize>, plain_mz: bool) -> WriterProperties {
        let mut b = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .set_max_row_group_row_count(cap)
            .set_statistics_enabled(EnabledStatistics::Page);
        if plain_mz {
            b = b
                .set_column_dictionary_enabled(ColumnPath::from("mz"), false)
                .set_column_dictionary_page_size_limit(ColumnPath::from("rt.list.item"), 512)
                .set_data_page_row_count_limit(cap.unwrap_or(1 << 20));
        }
        b.build()
    }

    fn serial(batches: &[RecordBatch], props: WriterProperties) -> Vec<u8> {
        let mut out = Vec::new();
        let mut w = ArrowWriter::try_new(&mut out, batches[0].schema(), Some(props)).unwrap();
        for b in batches {
            w.write(b).unwrap();
        }
        w.close().unwrap();
        out
    }

    fn parallel(
        batches: &[RecordBatch],
        props: WriterProperties,
        pool: Option<Arc<CodecPool>>,
    ) -> Vec<u8> {
        in_flight(batches, props, pool, 1)
    }

    fn in_flight(
        batches: &[RecordBatch],
        props: WriterProperties,
        pool: Option<Arc<CodecPool>>,
        n: usize,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        let mut w = ColumnEncoder::try_new(&mut out, batches[0].schema(), props, pool)
            .unwrap()
            .with_row_groups_in_flight(n);
        for b in batches {
            w.write(b).unwrap();
        }
        w.into_inner().unwrap();
        out
    }

    /// The contract of the module: over several row groups, list columns, nulls, empty
    /// batches, batches that straddle a row-group boundary and batches that are not a
    /// multiple of the encoder's 1,024-value mini-batch, the parallel encoder writes the
    /// serial [`ArrowWriter`]'s file byte for byte, on a pool of any size and without one.
    #[test]
    fn the_parallel_encoder_writes_the_serial_writers_bytes() {
        let pools: Vec<Option<Arc<CodecPool>>> = vec![
            None,
            Some(CodecPool::new(1).unwrap()),
            Some(CodecPool::new(4).unwrap()),
        ];
        // (batch sizes, row-group cap, planned properties)
        let cases: Vec<(Vec<usize>, Option<usize>, bool)> = vec![
            (vec![5_000], Some(1_024), false),
            (
                vec![0, 1_000, 0, 3_333, 1, 0, 2_047, 2_500],
                Some(2_048),
                false,
            ),
            (vec![700; 13], Some(3_000), true),
            (vec![10_000, 10_000], None, false),
            (vec![4_096, 4_096, 4_096], Some(4_096), true),
            (vec![1], Some(1), false),
            (vec![0], Some(10), false),
        ];
        for (sizes, cap, planned) in cases {
            let mut first = 0usize;
            let batches: Vec<RecordBatch> = sizes
                .iter()
                .map(|&n| {
                    let b = batch(first, n);
                    first += n;
                    b
                })
                .collect();
            let want = serial(&batches, props(cap, planned));
            for pool in &pools {
                let got = parallel(&batches, props(cap, planned), pool.clone());
                assert!(
                    got == want,
                    "sizes {sizes:?} cap {cap:?} planned {planned} threads {:?}: {} bytes \
                     against the serial writer's {}",
                    pool.as_ref().map(|p| p.threads()),
                    got.len(),
                    want.len()
                );
            }
            // Row groups encoded as codec-pool jobs, 2 and 16 at once, write the same bytes.
            for n in [2, 16] {
                let pool = Some(CodecPool::new(n).unwrap());
                let got = in_flight(&batches, props(cap, planned), pool, n);
                assert!(
                    got == want,
                    "sizes {sizes:?} cap {cap:?} planned {planned} in flight {n}: {} bytes \
                     against the serial writer's {}",
                    got.len(),
                    want.len()
                );
            }
        }
    }

    /// A features-shaped table: many float columns of every cardinality, so the columns of a
    /// row group really are spread over the pool's threads, some falling back from their
    /// dictionary part-way through a chunk.
    fn wide(first: usize, n: usize) -> RecordBatch {
        let mut fields = Vec::new();
        let mut cols: Vec<ArrayRef> = Vec::new();
        for c in 0..48usize {
            fields.push(Field::new(format!("f{c}"), DataType::Float64, c % 5 == 0));
            let modulus = [2usize, 20, 700, 5_000, usize::MAX][c % 5];
            cols.push(Arc::new(Float64Array::from_iter((first..first + n).map(
                |r| {
                    let v = ((r * (c + 1) * 2_654_435_761) % modulus.min(1 << 40)) as f64 * 0.37;
                    (c % 5 != 0 || r % 13 != 0).then_some(v)
                },
            ))));
        }
        RecordBatch::try_new(Arc::new(Schema::new(fields)), cols).unwrap()
    }

    #[test]
    fn a_wide_table_on_a_pool_is_the_serial_writers_file() {
        let pool = Some(CodecPool::new(6).unwrap());
        let mut first = 0usize;
        let batches: Vec<RecordBatch> = [3_001usize, 0, 4_999, 12_000, 1, 7_777]
            .iter()
            .map(|&n| {
                let b = wide(first, n);
                first += n;
                b
            })
            .collect();
        for cap in [Some(5_000usize), Some(16_384), None] {
            let props = || {
                let mut b = WriterProperties::builder()
                    .set_compression(Compression::SNAPPY)
                    .set_max_row_group_row_count(cap)
                    .set_data_page_row_count_limit(cap.unwrap_or(20_000));
                for c in (0..48).step_by(3) {
                    b = b.set_column_dictionary_page_size_limit(
                        ColumnPath::from(format!("f{c}").as_str()),
                        4_096,
                    );
                }
                b.build()
            };
            let want = serial(&batches, props());
            let got = parallel(&batches, props(), pool.clone());
            assert!(
                got == want,
                "cap {cap:?}: {} bytes against {}",
                got.len(),
                want.len()
            );
        }
    }

    /// External rayon pools use the codec pool via `Claim::run` (executing on a codec worker),
    /// while re-entrant calls from inside a codec worker fall back cleanly to serial.
    #[test]
    fn a_writer_inside_a_rayon_pool_encodes_on_its_own_thread() {
        let codec = Some(CodecPool::new(3).unwrap());
        let outer = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let batches = vec![wide(0, 9_000), wide(9_000, 2_000)];
        let props = || {
            WriterProperties::builder()
                .set_max_row_group_row_count(Some(4_000))
                .build()
        };
        let want = serial(&batches, props());
        assert!(claim(&codec).is_some(), "a plain thread uses the pool");
        let got = outer.install(|| {
            let turn = claim(&codec).expect("an external rayon worker uses the codec pool");
            assert!(
                turn.run(in_codec_pool),
                "Claim::run executes on a CodecPool worker"
            );
            drop(turn);
            parallel(&batches, props(), codec.clone())
        });
        assert!(got == want);
        let reentrant = codec.as_ref().unwrap().pool.install(|| {
            assert!(in_codec_pool());
            assert!(claim(&codec).is_none(), "a codec-pool worker does not");
            parallel(&batches, props(), codec.clone())
        });
        assert!(reentrant == want);
        assert_eq!(codec.as_ref().unwrap().callers.load(Ordering::Acquire), 0);
    }

    /// A pool gives out as many turns as it has threads and no more, so a caller beyond
    /// that works on its own thread, and a released turn is available again.
    #[test]
    fn a_saturated_pool_sends_the_next_caller_to_its_own_thread() {
        let codec = Some(CodecPool::new(2).unwrap());
        let a = claim(&codec).expect("first turn");
        let b = claim(&codec).expect("second turn");
        assert!(
            claim(&codec).is_none(),
            "a third caller encodes on its own thread"
        );
        drop(a);
        let c = claim(&codec).expect("a released turn is given out again");
        drop((b, c));
        assert!(claim(&codec).is_some());
        assert!(claim(&None).is_none(), "no pool, no turn");
    }

    /// More concurrent writers than the pool has threads: whichever of them get a turn and
    /// whichever encode on their own thread, every file is the serial writer's.
    #[test]
    fn concurrent_writers_beyond_the_pool_size_write_the_serial_writers_file() {
        let codec = Some(CodecPool::new(2).unwrap());
        let batches = vec![wide(0, 6_000), wide(6_000, 3_500)];
        let props = || {
            WriterProperties::builder()
                .set_max_row_group_row_count(Some(2_500))
                .build()
        };
        let want = serial(&batches, props());
        let files: Vec<Vec<u8>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..6)
                .map(|_| s.spawn(|| parallel(&batches, props(), codec.clone())))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for got in files {
            assert!(got == want);
        }
        assert_eq!(
            codec.as_ref().unwrap().callers.load(Ordering::Acquire),
            0,
            "every turn was released"
        );
    }

    /// The groups in flight are bounded by the codec pool: at most its threads, none without
    /// a pool (`--threads 1`, `MUMDIA_PARQUET_THREADS` 0 or 1) and none without a row cap.
    #[test]
    fn row_groups_in_flight_are_bounded_by_the_codec_pool() {
        let b = batch(0, 10);
        let capped = || {
            WriterProperties::builder()
                .set_max_row_group_row_count(Some(4))
                .build()
        };
        let enc = |props, pool, n| {
            ColumnEncoder::try_new(Vec::new(), b.schema(), props, pool)
                .unwrap()
                .with_row_groups_in_flight(n)
                .row_groups_in_flight()
        };
        assert_eq!(enc(capped(), Some(CodecPool::new(3).unwrap()), 16), 3);
        assert_eq!(enc(capped(), Some(CodecPool::new(8).unwrap()), 2), 2);
        assert_eq!(enc(capped(), None, 16), 1);
        assert_eq!(enc(capped(), Some(CodecPool::new(4).unwrap()), 0), 1);
        let uncapped = WriterProperties::builder()
            .set_max_row_group_row_count(None)
            .build();
        assert_eq!(enc(uncapped, Some(CodecPool::new(4).unwrap()), 16), 1);
        // From an external rayon pool groups dispatch through the codec pool; from inside
        // the codec pool itself they encode serially; both write the exact same file.
        let batches = vec![wide(0, 9_000), wide(9_000, 2_000)];
        let props = || {
            WriterProperties::builder()
                .set_max_row_group_row_count(Some(2_000))
                .build()
        };
        let want = serial(&batches, props());
        let outer = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let codec = CodecPool::new(4).unwrap();
        let got = outer.install(|| in_flight(&batches, props(), Some(Arc::clone(&codec)), 4));
        assert!(got == want);
        let reentrant = codec
            .pool
            .install(|| in_flight(&batches, props(), Some(Arc::clone(&codec)), 4));
        assert!(reentrant == want);
        assert_eq!(codec.callers.load(Ordering::Acquire), 0);
        assert_eq!(codec.in_flight_bytes.load(Ordering::Acquire), 0);
    }

    /// A batch that spans many row groups is split in a loop. The split used to call `write`
    /// once per group, each call inside the previous one, so this batch went 20,000 calls
    /// deep on a test thread's stack.
    #[test]
    fn a_batch_of_many_row_groups_is_split_without_recursion() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let ids: ArrayRef = Arc::new(Int32Array::from_iter_values(0..20_000));
        let b = RecordBatch::try_new(schema, vec![ids]).unwrap();
        let props = || {
            WriterProperties::builder()
                .set_max_row_group_row_count(Some(1))
                .build()
        };
        let got = in_flight(std::slice::from_ref(&b), props(), None, 1);
        assert!(got == serial(std::slice::from_ref(&b), props()));
    }

    /// A cap of no rows is refused, by the properties or by the encoder: under it the split
    /// wrote nothing and called itself with the same batch for ever.
    #[test]
    fn a_cap_of_no_rows_is_refused() {
        let refused = std::panic::catch_unwind(|| {
            let props = WriterProperties::builder()
                .set_max_row_group_row_count(Some(0))
                .build();
            let b = batch(0, 10);
            ColumnEncoder::try_new(Vec::new(), b.schema(), props, None).is_err()
        });
        assert!(refused.unwrap_or(true));
    }

    /// The encoder refuses the row-group splits it does not reproduce rather than writing a
    /// file the serial writer would not have written.
    #[test]
    fn a_byte_cap_is_refused() {
        let props = WriterProperties::builder()
            .set_max_row_group_bytes(Some(1 << 20))
            .build();
        let b = batch(0, 10);
        assert!(ColumnEncoder::try_new(Vec::new(), b.schema(), props, None).is_err());
    }

    /// A 1-thread external rayon pool running `rayon::join(task_a, task_b)` must not
    /// self-deadlock when `task_a` holds a `MutexGuard` across a `CodecPool` write and
    /// `task_b` locks the same `Mutex`. Proves `Claim::run` avoids `in_worker_cross` stealing.
    #[test]
    fn external_rayon_worker_holding_mutex_does_not_deadlock_via_work_stealing() {
        let codec = Some(CodecPool::new(3).unwrap());
        let batches = vec![wide(0, 3_000), wide(3_000, 1_500)];
        let p = || {
            WriterProperties::builder()
                .set_max_row_group_row_count(Some(2_000))
                .build()
        };
        let want = serial(&batches, p());
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let outer = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap();
            let lock = std::sync::Mutex::new(0usize);
            let (got, seen) = outer.install(|| {
                rayon::join(
                    || {
                        let mut guard = lock.lock().unwrap();
                        let out = parallel(&batches, p(), codec.clone());
                        *guard += 1;
                        out
                    },
                    || {
                        let mut guard = lock.lock().unwrap();
                        *guard += 1;
                        *guard
                    },
                )
            });
            let _ = tx.send((got, seen, *lock.lock().unwrap()));
        });
        let (got, seen, total) = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("external rayon worker deadlocked via work-stealing");
        assert!(got == want);
        assert_eq!(seen, 2);
        assert_eq!(total, 2);
    }

    #[test]
    fn submit_enforces_exact_in_flight_cap_and_callers_and_byte_budget() {
        let batches: Vec<RecordBatch> = [0usize, 1_200, 2_500, 700, 3_100]
            .iter()
            .scan(0usize, |first, &n| {
                let b = batch(*first, n);
                *first += n;
                Some(b)
            })
            .collect();
        let make_props = |cap| {
            WriterProperties::builder()
                .set_compression(Compression::SNAPPY)
                .set_max_row_group_row_count(Some(cap))
                .build()
        };
        let want = serial(&batches, make_props(1_000));
        let pool = CodecPool::new(4).unwrap();
        for cap_in_flight in [2usize, 4] {
            let mut out = Vec::new();
            let mut w = ColumnEncoder::try_new(
                &mut out,
                batches[0].schema(),
                make_props(1_000),
                Some(Arc::clone(&pool)),
            )
            .unwrap()
            .with_row_groups_in_flight(cap_in_flight);
            for b in &batches {
                w.write(b).unwrap();
                let live = w.pending.len() + usize::from(w.in_progress.is_some());
                assert!(
                    live <= w.in_flight,
                    "cap {cap_in_flight}: live {live} exceeded in_flight {}",
                    w.in_flight
                );
            }
            w.into_inner().unwrap();
            assert!(out == want, "cap {cap_in_flight} bytes differ");
        }
        assert_eq!(pool.callers.load(Ordering::Acquire), 0);
        assert_eq!(pool.in_flight_bytes.load(Ordering::Acquire), 0);

        let tight = CodecPool::with_max_in_flight_bytes(4, 16 * 1024).unwrap();
        let files: Vec<Vec<u8>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    s.spawn(|| in_flight(&batches, make_props(1_000), Some(Arc::clone(&tight)), 4))
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for got in files {
            assert!(got == want);
        }
        assert_eq!(tight.callers.load(Ordering::Acquire), 0);
        assert_eq!(tight.in_flight_bytes.load(Ordering::Acquire), 0);

        let big = batch(0, 1_000);
        let schema = big.schema();
        let compacted = compact_batch(&schema, &big.slice(100, 50)).unwrap();
        assert!(
            compacted.get_array_memory_size() < big.get_array_memory_size() / 4,
            "compacted {} vs full {}",
            compacted.get_array_memory_size(),
            big.get_array_memory_size()
        );

        let multi_rg = vec![batch(0, 2_000)];
        let split_want = serial(&multi_rg, make_props(300));
        let split_got = in_flight(&multi_rg, make_props(300), Some(Arc::clone(&pool)), 4);
        assert!(split_got == split_want);
        assert_eq!(pool.callers.load(Ordering::Acquire), 0);
        assert_eq!(pool.in_flight_bytes.load(Ordering::Acquire), 0);
    }

    #[test]
    fn codec_threads_for_budget_scales_above_16_and_preserves_serial_at_1() {
        for (ceiling, expected) in [
            (0usize, 1usize),
            (1, 1),
            (2, 2),
            (8, 8),
            (16, 8),
            (24, 12),
            (32, 16),
            (64, 16),
            (128, 16),
        ] {
            assert_eq!(
                codec_threads_for_budget(ceiling),
                expected,
                "ceiling={ceiling}"
            );
        }
    }

    #[test]
    fn claim_run_propagates_panics_and_releases_caller_permit() {
        let pool = Some(CodecPool::new(2).unwrap());
        let plain = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let turn = claim(&pool).expect("plain thread turn");
            turn.run::<()>(|| panic!("boom plain"));
        }));
        assert!(plain.is_err());
        assert_eq!(pool.as_ref().unwrap().callers.load(Ordering::Acquire), 0);

        let outer = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let from_rayon = outer.install(|| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let turn = claim(&pool).expect("external rayon turn");
                turn.run::<()>(|| panic!("boom rayon"));
            }))
        });
        assert!(from_rayon.is_err());
        assert_eq!(pool.as_ref().unwrap().callers.load(Ordering::Acquire), 0);
    }
}
