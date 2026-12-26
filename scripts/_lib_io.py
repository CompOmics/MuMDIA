"""Parquet writing for the library-recipe helpers, in the encoding the engine accepts.

The engine rejects a parquet whose string columns are `large_string` rather than
`string`: `Table::read` fails with `column 'peptidoform' is not utf8`
(CLAUDE.md, "Sidecar and IO contracts"). `pandas.DataFrame.to_parquet` chooses the
width itself, and pandas 3.x with pyarrow 25 chooses `large_string`, so the four
library helpers silently produced libraries the engine refuses to load. The failure
is version-dependent, which is worse than a plain bug: it works for whoever wrote
the script and fails for the next person, at load time, on a file that looks fine.

`write_engine_parquet` narrows the large variants back and pins snappy, so a helper
cannot emit a library the engine will not read.

Shared rather than copied into each helper because it is a correctness contract:
four copies would drift, and the one that drifts is the one that produces an
unreadable library. Python puts a script's own directory on `sys.path`, so
`from _lib_io import write_engine_parquet` resolves no matter where the helper is
invoked from.
"""

from __future__ import annotations

import contextlib
import os
import re
import sys

import pyarrow as pa
import pyarrow.parquet as pq


def narrow_type(ty: pa.DataType) -> pa.DataType:
    """Replace the 64-bit-offset arrow types with the 32-bit ones the engine reads.

    Recursive: a `large_list<large_string>` has to be narrowed at both levels, and
    the fragment tables do carry list columns. A dictionary column (a pandas
    `Categorical`, which the protein annotation helpers below build to keep a
    per-row string column cheap in memory) is decoded to its value type: the engine
    reads plain utf8 columns, and parquet dictionary-encodes them on disk anyway.
    """
    if pa.types.is_dictionary(ty):
        return narrow_type(ty.value_type)
    if pa.types.is_large_string(ty):
        return pa.string()
    if pa.types.is_large_binary(ty):
        return pa.binary()
    if pa.types.is_large_list(ty):
        return pa.list_(narrow_type(ty.value_type))
    if pa.types.is_list(ty):
        return pa.list_(narrow_type(ty.value_type))
    if pa.types.is_struct(ty):
        return pa.struct([pa.field(f.name, narrow_type(f.type), f.nullable) for f in ty])
    return ty


def _rebased(col: pa.ChunkedArray) -> pa.ChunkedArray:
    """`col` with every non-zero-offset chunk copied so its offsets start at zero.

    A chunk that is a non-zero slice of a larger array keeps the parent's offset buffer,
    and the `large_string -> string` cast rejects the slice when the parent's offsets past
    the slice's end exceed 2 GiB ("input array too large"), however small the slice itself
    is. `concat_arrays` of a single chunk materialises it with its own offsets, after which
    the cast sees only the slice's bytes. Chunks whose `offset == 0` already start at zero
    and are returned zero-copy without duplicating their string buffer.
    """
    if all(c.offset == 0 for c in col.chunks):
        return col
    return pa.chunked_array(
        [c if c.offset == 0 else pa.concat_arrays([c]) for c in col.chunks],
        type=col.type,
    )


def _narrow_schema(schema: pa.Schema) -> pa.Schema:
    narrowed = pa.schema(
        [pa.field(f.name, narrow_type(f.type), f.nullable) for f in schema]
    )
    return schema if narrowed == schema else narrowed


def narrow_table(table: pa.Table) -> pa.Table:
    """An arrow Table cast to the 32-bit-offset encoding the engine accepts.

    Separate from `to_engine_table` because not every producer starts from pandas:
    a table built with `pa.array` calls directly, and a string built by `pa.array` from a numpy object array is just as likely to come out
    `large_string` as one pandas chose.
    """
    schema = _narrow_schema(table.schema)
    if schema == table.schema:
        return table
    cols = []
    for i, field in enumerate(table.schema):
        col = table.column(i)
        narrowing = field.type != schema.field(i).type
        if narrowing and (pa.types.is_large_string(field.type) or pa.types.is_large_binary(field.type)):
            col = _rebased(col)
        cols.append(col)
    return pa.Table.from_arrays(cols, schema=table.schema).cast(schema)


# Rows converted per slice when a DataFrame becomes an arrow Table. A `string` array holds
# at most 2 GiB of character data (32-bit offsets), and `Table.from_pandas` converts a column
# as ONE array, so past that size pandas 3 / pyarrow 25 produce a `large_string` array that
# `narrow_table` cannot cast back ("Failed casting from large_string to string: input array
# too large"). Measured on the 285M-row 8-12-mer immunopeptidomics precursor table: the
# `peptidoform` column alone is 4.5 GB, and the reverse-decoy builder failed at the final
# write after 70 minutes. Converting in slices keeps every array under the limit; the
# resulting table is chunked, which parquet writes as row groups and the engine reads
# row group by row group.
SLICE_ROWS = 4_000_000


def to_engine_table(df) -> pa.Table:
    """A pandas DataFrame as an arrow Table the engine will accept, of any row count."""
    n = len(df)
    if n <= SLICE_ROWS:
        return narrow_table(pa.Table.from_pandas(df, preserve_index=False))
    parts = []
    for start in range(0, n, SLICE_ROWS):
        part = narrow_table(pa.Table.from_pandas(df.iloc[start:start + SLICE_ROWS], preserve_index=False))
        # A slice whose object column happens to be all-null converts to type `null`; cast
        # it to the first slice's schema so the concatenation is one type per column.
        if parts and part.schema != parts[0].schema:
            part = part.cast(parts[0].schema)
        parts.append(part)
    return pa.concat_tables(parts)


# Row group size for streaming parquet writes: pyarrow's own default max_row_group_length
# (1 Mi rows since pyarrow 15), keeping each converted/narrowed chunk well under the 2 GiB
# 32-bit string offset limit and capping peak Arrow memory to one row group at a time.
WRITE_ROW_GROUP = 1 << 20


def write_engine_parquet(df, path) -> None:
    """Write `df` to `path` as snappy parquet with 32-bit-offset string columns,
    streaming in `WRITE_ROW_GROUP`-row groups so the whole table is never held in Arrow.

    Use this instead of `df.to_parquet(path, index=False)` anywhere the output is
    read back by the engine.
    """
    n = len(df)
    if n == 0:
        pq.write_table(
            narrow_table(pa.Table.from_pandas(df, preserve_index=False)),
            str(path),
            compression="snappy",
        )
        return
    schema = _narrow_schema(pa.Schema.from_pandas(df, preserve_index=False))
    with pq.ParquetWriter(str(path), schema, compression="snappy") as writer:
        for start in range(0, n, WRITE_ROW_GROUP):
            part = narrow_table(
                pa.Table.from_pandas(
                    df.iloc[start:start + WRITE_ROW_GROUP],
                    preserve_index=False,
                )
            )
            # A slice whose object column happens to be all-null converts to type `null`;
            # cast it to the full-DataFrame schema so every row group shares one type.
            if part.schema != schema:
                part = part.cast(schema)
            writer.write_table(part, row_group_size=WRITE_ROW_GROUP)
            del part
            pa.default_memory_pool().release_unused()


@contextlib.contextmanager
def atomic_output(path):
    """Yield a temporary path beside `path` and rename it onto `path` on a clean exit.

    A worker killed mid-write then leaves no file under the name the engine reads, and a
    failed one removes its partial file. The `.tmp-<pid>` token is the one the desktop
    application's sweep of a stopped run removes."""
    tmp = f"{path}.tmp-{os.getpid()}"
    try:
        yield tmp
        os.replace(tmp, str(path))
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise


def write_engine_table(table, path) -> None:
    """As `write_engine_parquet`, for a caller that already holds an arrow Table,
    streaming in `WRITE_ROW_GROUP`-row groups so narrowing never doubles the whole table."""
    schema = _narrow_schema(table.schema)
    n = table.num_rows
    if n == 0:
        pq.write_table(narrow_table(table), str(path), compression="snappy")
        return
    with pq.ParquetWriter(str(path), schema, compression="snappy") as writer:
        for start in range(0, n, WRITE_ROW_GROUP):
            part = narrow_table(table.slice(start, min(WRITE_ROW_GROUP, n - start)))
            if part.schema != schema:
                part = part.cast(schema)
            writer.write_table(part, row_group_size=WRITE_ROW_GROUP)
            del part
            pa.default_memory_pool().release_unused()


def read_parquet_table(path, columns=None) -> pa.Table:
    """Read a parquet file synchronously without waking Arrow's C++ thread pools.

    Conda-forge libarrow 26's global CPU/IO thread pools intermittently abort at process
    exit (`terminate called without an active exception`, SIGABRT) when a short-lived
    helper finishes right after parallel parquet reads. Reading through `ParquetFile`
    with `pre_buffer=False` and `use_threads=False` avoids spawning those pools.
    """
    pf = pq.ParquetFile(str(path), pre_buffer=False)
    try:
        return pf.read(columns=columns, use_threads=False)
    finally:
        pf.close()


def read_parquet_df(path, columns=None):
    """Read a parquet file into a pandas DataFrame without waking Arrow's C++ thread pools."""
    return read_parquet_table(path, columns=columns).to_pandas(use_threads=False)


# Thread-pool environment variables honored by OpenMP, MKL, OpenBLAS, NumExpr and Accelerate.
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def pin_thread_env(threads: int) -> int:
    """Unconditionally pin BLAS/OpenMP worker thread counts to `max(1, int(threads))`.

    Overwrites rather than using `setdefault`: the engine's `apply_threads` pre-sets
    `OMP_NUM_THREADS` to the full logical CPU count before spawning sidecars, which
    otherwise causes N workers x N threads oversubscription.
    """
    n = max(1, int(threads))
    val = str(n)
    for var in THREAD_ENV_VARS:
        os.environ[var] = val
    return n


def _read_int_file(path: str) -> int | None:
    try:
        with open(path, encoding="ascii") as fh:
            raw = fh.read().strip()
        if not raw or raw == "max":
            return None
        return int(raw)
    except (OSError, ValueError):
        return None


def _linux_available_ram_bytes(
    meminfo: str = "/proc/meminfo",
    cgroup_v2: str = "/sys/fs/cgroup",
    cgroup_v1: str = "/sys/fs/cgroup/memory",
) -> int | None:
    """Available memory on Linux: `MemAvailable` intersected with cgroup v2/v1 headroom."""
    host_avail = None
    try:
        with open(meminfo, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    host_avail = int(line.split()[1]) * 1024
                    break
    except (OSError, ValueError, IndexError):
        host_avail = None

    cg_avail = None
    # cgroup v2
    cg_max = _read_int_file(os.path.join(cgroup_v2, "memory.max"))
    if cg_max is not None and cg_max > 0:
        cg_cur = _read_int_file(os.path.join(cgroup_v2, "memory.current"))
        if cg_cur is not None and cg_cur >= 0:
            cg_avail = max(0, cg_max - cg_cur)
    # cgroup v1 fallback
    if cg_avail is None:
        cg_max = _read_int_file(os.path.join(cgroup_v1, "memory.limit_in_bytes"))
        if cg_max is not None and 0 < cg_max < (1 << 60):
            cg_cur = _read_int_file(os.path.join(cgroup_v1, "memory.usage_in_bytes"))
            if cg_cur is not None and cg_cur >= 0:
                cg_avail = max(0, cg_max - cg_cur)

    if host_avail is not None and cg_avail is not None:
        return min(host_avail, cg_avail)
    return host_avail if host_avail is not None else cg_avail


def available_ram_bytes() -> int | None:
    """Physical memory currently available to this process in bytes, or None if unknown.

    Pure stdlib (no `psutil`): Windows queries `GlobalMemoryStatusEx`, Linux reads
    `/proc/meminfo` (`MemAvailable`) bounded by cgroup v2/v1 memory limits. Never raises.
    """
    try:
        if sys.platform == "win32":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            m = _MemStatus()
            m.dwLength = ctypes.sizeof(_MemStatus)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return None
            return int(m.ullAvailPhys)
        return _linux_available_ram_bytes()
    except Exception:  # noqa: BLE001 - best-effort sizing; never fatal
        return None


# Bounded fan-out and memory budgets for `sort_fragments_by_candidate`.
SORT_MAX_OPEN_WRITERS = 64          # Hard cap on simultaneously open ParquetWriters per pass
SORT_TARGET_BUCKET_ROWS = 15_000_000  # ~1-2 GB Arrow per Pass-2 bucket; oversized buckets split recursively
SORT_TOTAL_BUFFER_ROWS = 8_388_608  # 8 Mi rows (~400 MB) max buffered across Pass-1 buckets before flushing all
SORT_MAX_SPLIT_DEPTH = 6            # 64^6 > 2^32 guarantees termination for any uint32 candidate_id distribution


def _candidate_id_range(pf: pq.ParquetFile) -> tuple[int, int | None, int | None, bool, bool]:
    """Inspect `pf` footer statistics for `candidate_id`, falling back to a single-column scan.

    Returns `(n_rows, lo, hi, have_stats, monotonic_rgs)`.
    """
    n_rows = pf.metadata.num_rows
    if n_rows == 0:
        return 0, None, None, True, True
    cid_idx = pf.schema_arrow.get_field_index("candidate_id")
    lo = None
    hi = None
    prev_max = None
    have_stats = True
    monotonic_rgs = True
    for i in range(pf.num_row_groups):
        rg = pf.metadata.row_group(i)
        if rg.num_rows == 0:
            continue
        st = rg.column(cid_idx).statistics
        if (
            st is None
            or not st.has_min_max
            or st.min is None
            or st.max is None
            or (st.null_count or 0) != 0
        ):
            have_stats = False
            break
        rg_min = int(st.min)
        rg_max = int(st.max)
        if prev_max is not None and prev_max > rg_min:
            monotonic_rgs = False
        prev_max = rg_max
        lo = rg_min if lo is None else min(lo, rg_min)
        hi = rg_max if hi is None else max(hi, rg_max)
    if not have_stats:
        lo = None
        hi = None
        monotonic_rgs = False
        for i in range(pf.num_row_groups):
            rg = pf.metadata.row_group(i)
            if rg.num_rows == 0:
                continue
            arr = (
                pf.read_row_group(i, columns=["candidate_id"], use_threads=False)
                .column(0)
                .combine_chunks()
                .to_numpy(zero_copy_only=False)
            )
            if arr.size == 0:
                continue
            rg_min = int(arr.min())
            rg_max = int(arr.max())
            lo = rg_min if lo is None else min(lo, rg_min)
            hi = rg_max if hi is None else max(hi, rg_max)
    return n_rows, lo, hi, have_stats, monotonic_rgs


def _flush_bucket_buffers(bufs, writers, stack, work: str, schema: pa.Schema) -> None:
    """Flush ALL non-empty bucket buffers together so no sparse bucket pins old parent slices."""
    for k, parts in enumerate(bufs):
        if not parts:
            continue
        merged = parts[0] if len(parts) == 1 else pa.concat_tables(parts)
        parts.clear()
        if writers[k] is None:
            writers[k] = stack.enter_context(
                pq.ParquetWriter(
                    os.path.join(work, f"bucket_{k:04d}.parquet"),
                    schema,
                    compression="snappy",
                )
            )
        writers[k].write_table(merged, row_group_size=WRITE_ROW_GROUP)
        del merged
    pa.default_memory_pool().release_unused()


class BucketPartitioner:
    """Single-pass O(N) range partitioner feeding `candidate_id`-ordered buckets."""

    def __init__(self, work: str, fanout: int, lo: int, hi: int, schema: pa.Schema, stack):
        import numpy as np

        span = hi - lo + 1
        fanout = max(1, min(int(fanout), span))
        self.work = work
        self.fanout = fanout
        self.lo = lo
        self.hi = hi
        self.width = (span + fanout - 1) // fanout
        self.b_dtype = np.uint8 if fanout <= 256 else np.int32
        self.schema = schema
        self.stack = stack
        self.bufs = [[] for _ in range(fanout)]
        self.writers = [None] * fanout
        self.buffered_rows = 0

    def add_table(self, t: pa.Table) -> None:
        import numpy as np

        m = t.num_rows
        if m == 0:
            return
        cid_i64 = (
            t.column("candidate_id")
            .combine_chunks()
            .to_numpy(zero_copy_only=False)
            .astype(np.int64, copy=False)
        )
        b = ((cid_i64 - self.lo) // self.width).astype(self.b_dtype, copy=False)
        del cid_i64
        first_b = int(b[0])
        if np.all(b == first_b):
            self.bufs[first_b].append(t)
            del b
        else:
            counts = np.bincount(b, minlength=self.fanout)
            idx_dtype = np.int32 if m <= 0x7FFF_FFFF else np.int64
            order = np.argsort(b, kind="stable").astype(idx_dtype, copy=False)
            del b
            t_ord = t.take(pa.array(order))
            del t, order
            offset = 0
            for k in np.flatnonzero(counts):
                k = int(k)
                cnt = int(counts[k])
                self.bufs[k].append(t_ord.slice(offset, cnt))
                offset += cnt
            del t_ord
        self.buffered_rows += m
        if self.buffered_rows >= SORT_TOTAL_BUFFER_ROWS:
            _flush_bucket_buffers(self.bufs, self.writers, self.stack, self.work, self.schema)
            self.buffered_rows = 0

    def finish(self) -> list[str]:
        if self.buffered_rows > 0:
            _flush_bucket_buffers(self.bufs, self.writers, self.stack, self.work, self.schema)
            self.buffered_rows = 0
        return [
            os.path.join(self.work, f"bucket_{k:04d}.parquet")
            for k, w in enumerate(self.writers)
            if w is not None
        ]


def _partition_parquet(
    src_path, work: str, fanout: int, lo: int, hi: int, schema: pa.Schema
) -> list[str]:
    """Single-pass O(N) partition of `src_path` into at most `fanout` range buckets."""
    with contextlib.ExitStack() as stack:
        part = BucketPartitioner(work, fanout, lo, hi, schema, stack)
        pf = stack.enter_context(pq.ParquetFile(str(src_path), pre_buffer=False))
        for i in range(pf.num_row_groups):
            rg = pf.metadata.row_group(i)
            if rg.num_rows == 0:
                continue
            t = pf.read_row_group(i, use_threads=False)
            if t.num_rows == 0:
                del t
                continue
            part.add_table(t)
            del t
        return part.finish()


def _sort_and_stream_bucket(
    bp: str,
    out_writer: pq.ParquetWriter,
    schema: pa.Schema,
    target_bucket_rows: int,
    work: str,
    depth: int,
) -> int:
    """Sort one bucket (recursively sub-partitioning if oversized) and stream to `out_writer`."""
    import shutil
    import tempfile

    import numpy as np

    with pq.ParquetFile(bp, pre_buffer=False) as bpf:
        b_rows, b_lo, b_hi, _, _ = _candidate_id_range(bpf)
    if b_rows == 0:
        os.remove(bp)
        return 0

    if b_lo is not None and b_lo == b_hi:
        with pq.ParquetFile(bp, pre_buffer=False) as bpf:
            pending = []
            pending_rows = 0
            for i in range(bpf.num_row_groups):
                rg_rows = bpf.metadata.row_group(i).num_rows
                if rg_rows == 0:
                    continue
                pending.append(bpf.read_row_group(i, use_threads=False))
                pending_rows += rg_rows
                if pending_rows >= WRITE_ROW_GROUP:
                    merged = pending[0] if len(pending) == 1 else pa.concat_tables(pending)
                    pending.clear()
                    pending_rows = 0
                    out_writer.write_table(merged, row_group_size=WRITE_ROW_GROUP)
                    del merged
                    pa.default_memory_pool().release_unused()
            if pending:
                merged = pending[0] if len(pending) == 1 else pa.concat_tables(pending)
                pending.clear()
                out_writer.write_table(merged, row_group_size=WRITE_ROW_GROUP)
                del merged
                pa.default_memory_pool().release_unused()
        os.remove(bp)
        return b_rows

    max_sub_writers = SORT_MAX_OPEN_WRITERS - 1
    if (
        b_rows > target_bucket_rows
        and b_lo is not None
        and b_hi is not None
        and b_hi > b_lo
        and depth < SORT_MAX_SPLIT_DEPTH
        and max_sub_writers >= 2
    ):
        sub_work = tempfile.mkdtemp(prefix=f"sub_d{depth}_", dir=work)
        sub_fanout = min(
            max_sub_writers,
            max(2, (b_rows + target_bucket_rows - 1) // target_bucket_rows),
            b_hi - b_lo + 1,
        )
        try:
            sub_paths = _partition_parquet(bp, sub_work, sub_fanout, b_lo, b_hi, schema)
            os.remove(bp)
            total = 0
            for sp in sub_paths:
                total += _sort_and_stream_bucket(
                    sp, out_writer, schema, target_bucket_rows, sub_work, depth + 1
                )
            return total
        finally:
            shutil.rmtree(sub_work, ignore_errors=True)

    with pq.ParquetFile(bp, pre_buffer=False) as bpf:
        t = bpf.read(use_threads=False)
    os.remove(bp)
    n = t.num_rows
    cid = t.column("candidate_id").combine_chunks().to_numpy(zero_copy_only=False)
    if cid.size <= 1 or not np.any(cid[1:] < cid[:-1]):
        del cid
        for start in range(0, n, WRITE_ROW_GROUP):
            out_writer.write_table(
                t.slice(start, min(WRITE_ROW_GROUP, n - start)),
                row_group_size=WRITE_ROW_GROUP,
            )
    else:
        idx_dtype = np.int32 if n <= 0x7FFF_FFFF else np.int64
        idx = np.argsort(cid, kind="stable").astype(idx_dtype, copy=False)
        del cid
        for start in range(0, n, WRITE_ROW_GROUP):
            stop = min(start + WRITE_ROW_GROUP, n)
            chunk = t.take(pa.array(idx[start:stop]))
            out_writer.write_table(chunk, row_group_size=WRITE_ROW_GROUP)
            del chunk
        del idx
    del t
    pa.default_memory_pool().release_unused()
    return n


def sort_fragments_by_candidate(path, buckets: int = 64, tmp_dir=None) -> int:
    """Rewrite the fragment table at `path` ordered by `candidate_id`, in place, streaming.

    The engine reads one candidate-id range of a fragment table through its parquet
    row-group statistics (`Library::load_for_stage`), which needs the rows sorted by
    `candidate_id` at row-group granularity. An already-sorted table with valid
    row-group statistics returns immediately without rewriting or creating a temp dir.

    Otherwise, rows are partitioned in a single O(N) pass per level with at most
    `SORT_MAX_OPEN_WRITERS` open writers and bounded Arrow buffer memory
    (`SORT_TOTAL_BUFFER_ROWS`), recursively sub-partitioning any bucket exceeding
    `SORT_TARGET_BUCKET_ROWS` over its actual `[b_lo, b_hi]` range. Each leaf bucket is
    stable-sorted (preserving within-candidate order) and streamed in `WRITE_ROW_GROUP`
    chunks through `atomic_output`. Returns the row count.
    """
    import shutil
    import tempfile

    import numpy as np

    with pq.ParquetFile(str(path), pre_buffer=False) as pf:
        n_rows, lo, hi, have_stats, monotonic_rgs = _candidate_id_range(pf)
        if n_rows == 0:
            return 0
        schema = pf.schema_arrow
        cid_idx = schema.get_field_index("candidate_id")
        if have_stats and monotonic_rgs:
            already_sorted = True
            for i in range(pf.num_row_groups):
                rg = pf.metadata.row_group(i)
                if rg.num_rows <= 1:
                    continue
                st = rg.column(cid_idx).statistics
                if int(st.min) >= int(st.max):
                    continue
                cid = (
                    pf.read_row_group(i, columns=["candidate_id"], use_threads=False)
                    .column(0)
                    .combine_chunks()
                    .to_numpy(zero_copy_only=False)
                )
                if cid.size > 1 and np.any(cid[1:] < cid[:-1]):
                    already_sorted = False
                    break
            if already_sorted:
                return n_rows

    req_buckets = max(1, int(buckets))
    target_bucket_rows = SORT_TARGET_BUCKET_ROWS
    if req_buckets > SORT_MAX_OPEN_WRITERS:
        target_bucket_rows = min(
            target_bucket_rows,
            max(1, (n_rows + req_buckets - 1) // req_buckets),
        )
    auto_buckets = (n_rows + target_bucket_rows - 1) // target_bucket_rows
    desired_buckets = max(req_buckets, auto_buckets)
    span = hi - lo + 1
    fanout = max(1, min(desired_buckets, SORT_MAX_OPEN_WRITERS, span))

    work = tempfile.mkdtemp(
        prefix="sort_fragments_",
        dir=tmp_dir or os.path.dirname(os.path.abspath(str(path))) or None,
    )
    try:
        bucket_paths = _partition_parquet(path, work, fanout, lo, hi, schema)
        written = 0
        with atomic_output(path) as tmp:
            with pq.ParquetWriter(tmp, schema, compression="snappy") as out_writer:
                for bp in bucket_paths:
                    written += _sort_and_stream_bucket(
                        bp, out_writer, schema, target_bucket_rows, work, depth=0
                    )
            if written != n_rows:
                raise RuntimeError(
                    f"sort_fragments_by_candidate: wrote {written} of {n_rows} rows"
                )
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return n_rows


# ---------------------------------------------------------------------------------------
# Peptidoform text, the fragment table and its m/z bins: rules the helpers must apply alike.
# ---------------------------------------------------------------------------------------

# A bracketed modification, with the dash of a terminal group (`[Acetyl]-PEPK`).
STRIP_MODS = re.compile(r"-?\[[^\]]*\]-?")
# The ProForma N-terminal group, `[Name]-`, before the first residue.
NTERM = re.compile(r"^\[([^\]]*)\]-")


def strip_decoy(peptidoform: str) -> str:
    """The peptidoform without its `DECOY_` marker."""
    return peptidoform[6:] if peptidoform.startswith("DECOY_") else peptidoform


def stripped(peptidoform: str) -> str:
    """Residues of a peptidoform: no `DECOY_` marker, no modification, no terminal dash."""
    if "[" not in peptidoform and not peptidoform.startswith("DECOY_"):
        return peptidoform
    return STRIP_MODS.sub("", strip_decoy(peptidoform))


def il_key(sequence: str) -> str:
    """The sequence as the instrument sees it: I and L are isobaric (same residue mass, same
    fragment m/z), so two sequences that differ only by I/L are the same peptide (the
    engine's `digest::il_key`)."""
    return sequence.replace("I", "L")


# The fragment table every helper writes.
FRAGMENT_SCHEMA = pa.schema([
    pa.field("candidate_id", pa.uint32(), False),
    pa.field("mz", pa.float64(), False),
    pa.field("predicted_intensity", pa.float32(), False),
    pa.field("name", pa.string(), False),
    pa.field("ion_type", pa.string(), False),
    pa.field("ordinal", pa.int32(), False),
    pa.field("frag_charge", pa.int32(), False),
    pa.field("cardinality", pa.int32(), False),
])
# 0.01 Da bins for the fragment cardinality; wide enough for any fragment m/z.
MZ_BIN_MAX = 1_000_000


def mz_bins(mz):
    """0.01 Da bin of each fragment m/z, computed in float32 as the DIA-NN column is stored:
    the previous implementation multiplied the float32 pandas column by 100.0 and rounded in
    float32, and a bin that rounds differently in float64 would change `cardinality` for the
    same library, which is a feature downstream."""
    import numpy as np

    b = np.round(np.asarray(mz, dtype=np.float32) * np.float32(100.0)).astype(np.int64)
    return np.clip(b, 0, MZ_BIN_MAX - 1)


# ---------------------------------------------------------------------------------------
# Protein annotations: in the library itself, and the side table older libraries have.
#
# A library's `protein` column is the grouping key every later table inherits (the scored
# tables' `protein` and `protein_group`, quant, LFQ) and the one the engine reports. It is
# one string per precursor, `;`-separated for a shared peptide, and for an imported DIA-NN
# library it holds UniProt entry names (`ALBU_HUMAN`), so the accessions and gene names
# were lost at import. The annotations keep them without touching the key: per `protein`
# string, its accessions, entry names and genes. The engine joins them at report time to fill
# `protein_ids`, `protein_names` and `genes`, the last three columns of the TSVs; every
# identification and quantity is unchanged.
#
# Where they live (#299): in three optional columns of the precursor table itself
# (`ANNOTATION_COLUMNS`), which give every row the annotation of its `protein`, so a library
# carries them wherever its two tables are copied. The importer writes them, and every helper
# that writes a library keeps them: the decoy builders copy each target row, columns
# included, onto its decoy, and a library from before the columns existed gets them from the
# side table beside it (`embed_annotations`). That side table, `protein_annotations.parquet`
# (one row per `protein` key), is what the importer wrote beside a library before; the engine
# still reads it beside a library without the columns, and `mumdia digest` still writes one
# for a FASTA, which is how a FASTA-built library is annotated.
# ---------------------------------------------------------------------------------------

PROTEIN_ANNOTATIONS = "protein_annotations.parquet"
# The side table's columns, in order; all utf8 and non-null (empty when unknown). The key is
# unique and the rows ascend by it, so the bytes depend only on the content.
PROTEIN_ANNOTATION_COLUMNS = ("protein", "protein_ids", "protein_names", "genes", "description")
# The optional precursor-table columns: on every row, the annotation of that row's `protein`
# (utf8, `;`-separated, empty when unknown). All three or none. A decoy row carries its
# target's values (target and decoy rows stay alike in every column a decoy builder does not
# rewrite); the engine reads the target rows only (`protein_annotations::LIBRARY_COLUMNS`) and
# no stage of the search reads them, so they change no identification or quantity.
ANNOTATION_COLUMNS = ("protein_ids", "protein_names", "genes")


def annotations_path(precursors_path) -> str:
    """Where the protein annotation side table of the library at `precursors_path` lives."""
    import os

    return os.path.join(os.path.dirname(os.path.abspath(str(precursors_path))), PROTEIN_ANNOTATIONS)


def uniprot_fields(token: str):
    """(accession, entry name) of one FASTA header token or protein identifier.

    `db|ACCESSION|ENTRY_NAME` (UniProt `sp|` / `tr|`, and the same with a prefix such as
    `CON_sp|` or `ENTRAP_sp|`) gives its two fields; any other token is its own accession
    with no entry name. The engine's FASTA reader applies the same rule
    (`protein_annotations::uniprot_fields`)."""
    token = token.strip()
    parts = token.split("|")
    if len(parts) >= 3 and parts[1]:
        return parts[1], parts[2]
    return token, ""


def join_unique(values) -> str:
    """`;`-join of the non-empty values, each once, in first-occurrence order."""
    seen = []
    for v in values:
        v = v.strip()
        if v and v not in seen:
            seen.append(v)
    return ";".join(seen)


def _tokens(cell) -> list:
    """The `;`-separated values of one annotation cell."""
    return [t for t in ("" if cell is None else str(cell)).split(";") if t.strip()]


def write_protein_annotations(rows, path) -> int:
    """Write the annotation side table: `rows` maps a protein key to the dict of its columns
    (missing ones empty). Rows ascend by key. Returns the row count."""
    keys = sorted(k for k in rows if k)
    cols = {c: [] for c in PROTEIN_ANNOTATION_COLUMNS}
    for k in keys:
        r = rows[k]
        cols["protein"].append(k)
        for c in PROTEIN_ANNOTATION_COLUMNS[1:]:
            cols[c].append(str(r.get(c, "") or ""))
    schema = pa.schema([pa.field(c, pa.string(), False) for c in PROTEIN_ANNOTATION_COLUMNS])
    table = pa.table({c: pa.array(cols[c], pa.string()) for c in PROTEIN_ANNOTATION_COLUMNS},
                     schema=schema)
    pq.write_table(table, str(path), compression="snappy")
    return len(keys)


def read_protein_annotations(path) -> dict:
    """The annotation side table at `path` as {protein: {column: value}}, or {} when absent."""
    import os

    if not os.path.isfile(str(path)):
        return {}
    t = read_parquet_table(path).to_pydict()
    out = {}
    for i, k in enumerate(t.get("protein", [])):
        out[k] = {c: (t[c][i] if c in t and t[c][i] is not None else "")
                  for c in PROTEIN_ANNOTATION_COLUMNS[1:]}
    return out


def has_annotation_columns(columns) -> bool:
    """Whether a precursor table with these column names carries the annotation columns: all
    three, or none. A table with only some of them is refused, as the engine refuses it."""
    present = [c for c in ANNOTATION_COLUMNS if c in columns]
    if present and len(present) < len(ANNOTATION_COLUMNS):
        missing = [c for c in ANNOTATION_COLUMNS if c not in present]
        raise SystemExit(f"the library carries the protein annotation column(s) {present} but "
                         f"not {missing}; the three are written together")
    return bool(present)


def lookup_annotation(table, protein):
    """(protein_ids, protein_names, genes) of one `protein` key in an annotation table
    ({protein: {column: value}}): the key's own row, else the rows of its `;`-separated
    members, each value once, in member order. The engine's join
    (`ProteinAnnotations::lookup`)."""
    row = table.get(protein)
    if row is not None:
        return tuple(join_unique(_tokens(row.get(c, ""))) for c in ANNOTATION_COLUMNS)
    members = [table[m.strip()] for m in str(protein).split(";") if m.strip() in table]
    return tuple(join_unique(t for r in members for t in _tokens(r.get(c, "")))
                 for c in ANNOTATION_COLUMNS)


def _min_signed_int_dtype(n_cats: int):
    import numpy as np

    if n_cats <= 128:
        return np.int8
    if n_cats <= 32768:
        return np.int16
    if n_cats <= 0x8000_0000:
        return np.int32
    return np.int64


def annotate_precursors(df, table):
    """`df` (a precursor table) with the `ANNOTATION_COLUMNS` set from the annotation table
    `table` on each row's `protein` (`lookup_annotation`); a decoy row is looked up under its
    target's key, without the `DECOY_` prefix, so it carries its target's values.

    The columns are pandas `Categorical`s, one category per distinct value, so a library of
    hundreds of millions of rows costs a code per row here; the writer decodes them to the
    utf8 columns the engine reads (`narrow_type`), which parquet stores dictionary-encoded.
    `df` is changed in place and returned."""
    import numpy as np
    import pandas as pd

    if len(df) == 0:
        for c in ANNOTATION_COLUMNS:
            df[c] = pd.Categorical.from_codes(np.empty(0, dtype=np.int8), categories=[""])
        return df

    prot_s = df["protein"]
    if isinstance(prot_s.dtype, pd.CategoricalDtype):
        codes = prot_s.cat.codes.to_numpy(copy=False)
        keys_raw = [str(k) for k in prot_s.cat.categories]
    else:
        codes, keys_idx = pd.factorize(prot_s, sort=False)
        keys_raw = [str(k) for k in keys_idx]

    if (codes < 0).any():
        protein = prot_s.astype(str)
        if "label" in df.columns:
            decoy = (df["label"].astype(str) == "decoy") & protein.str.startswith("DECOY_")
            if decoy.any():
                protein = protein.where(~decoy, protein.str.slice(6))
        codes, keys = pd.factorize(protein, sort=False)
        cells = [lookup_annotation(table, k) for k in keys]
        for j, c in enumerate(ANNOTATION_COLUMNS):
            values = np.array([cell[j] for cell in cells] or [""], dtype=object)
            cats, inverse = np.unique(values, return_inverse=True)
            inv_small = inverse.astype(_min_signed_int_dtype(len(cats)), copy=False)
            df[c] = pd.Categorical.from_codes(inv_small[codes], categories=list(cats))
        return df

    decoy_pref_mask = np.array([k.startswith("DECOY_") for k in keys_raw], dtype=bool)
    if "label" in df.columns and decoy_pref_mask.any():
        lab = df["label"]
        if isinstance(lab.dtype, pd.CategoricalDtype):
            dec_codes = [i for i, v in enumerate(lab.cat.categories) if str(v) == "decoy"]
            if dec_codes:
                lcodes = lab.cat.codes.to_numpy(copy=False)
                is_decoy = lcodes == dec_codes[0]
                for dc in dec_codes[1:]:
                    is_decoy |= lcodes == dc
            else:
                is_decoy = np.zeros(len(df), dtype=bool)
        else:
            is_decoy = (lab == "decoy").to_numpy(dtype=bool, na_value=False)
        has_pref = decoy_pref_mask[codes]
        nondec_pref_rows = np.flatnonzero(has_pref & ~is_decoy)
        if nondec_pref_rows.size == 0:
            lookup_keys = [k[6:] if decoy_pref_mask[i] else k for i, k in enumerate(keys_raw)]
        else:
            colliding_codes = set(np.unique(codes[nondec_pref_rows]).tolist())
            dec_pref_rows = np.flatnonzero(has_pref & is_decoy)
            extra_keys = []
            remap_slots = {}
            upd_rows = np.empty(0, dtype=np.int64)
            if dec_pref_rows.size:
                dec_c = codes[dec_pref_rows]
                coll_dec_mask = np.isin(dec_c, list(colliding_codes))
                upd_rows = dec_pref_rows[coll_dec_mask]
                if upd_rows.size:
                    for c_i in np.unique(codes[upd_rows]).tolist():
                        slot = len(keys_raw) + len(extra_keys)
                        extra_keys.append(keys_raw[c_i][6:])
                        remap_slots[c_i] = slot
                    need_dtype = _min_signed_int_dtype(len(keys_raw) + len(extra_keys))
                    lut_c = np.arange(len(keys_raw), dtype=need_dtype)
                    for c_i, slot in remap_slots.items():
                        lut_c[c_i] = slot
                    codes = codes.astype(need_dtype, copy=True)
                    codes[upd_rows] = lut_c[codes[upd_rows]]
            lookup_keys = [
                (k[6:] if (decoy_pref_mask[i] and i not in colliding_codes) else k)
                for i, k in enumerate(keys_raw)
            ] + extra_keys
    else:
        lookup_keys = keys_raw

    n_slots = len(lookup_keys)
    if isinstance(prot_s.dtype, pd.CategoricalDtype) or n_slots != len(keys_raw):
        used_codes = np.unique(codes)
        if used_codes.size < n_slots:
            cells = [lookup_annotation(table, lookup_keys[int(i)]) for i in used_codes]
            u_dtype = _min_signed_int_dtype(int(used_codes.size))
            remap_used = np.zeros(n_slots, dtype=u_dtype)
            remap_used[used_codes] = np.arange(used_codes.size, dtype=u_dtype)
            codes = remap_used[codes]
        else:
            cells = [lookup_annotation(table, k) for k in lookup_keys]
    else:
        cells = [lookup_annotation(table, k) for k in lookup_keys]

    for j, c in enumerate(ANNOTATION_COLUMNS):
        values = np.array([cell[j] for cell in cells] or [""], dtype=object)
        cats, inverse = np.unique(values, return_inverse=True)
        inv_small = inverse.astype(_min_signed_int_dtype(len(cats)), copy=False)
        df[c] = pd.Categorical.from_codes(inv_small[codes], categories=list(cats))
    return df


def annotation_table_from_precursors(df) -> dict:
    """The annotation table ({protein: {column: value}}) a precursor table's
    `ANNOTATION_COLUMNS` amount to, read from its target rows: each key's values in row order,
    each once; a key whose three values are all empty gets no entry. The engine reads the
    same (`protein_annotations::from_library`)."""
    import numpy as np
    import pandas as pd

    cols = ["protein", *ANNOTATION_COLUMNS]
    if "label" in df.columns:
        lab = df["label"]
        if isinstance(lab.dtype, pd.CategoricalDtype):
            tgt_codes = [i for i, v in enumerate(lab.cat.categories) if str(v) == "target"]
            if tgt_codes:
                lcodes = lab.cat.codes.to_numpy(copy=False)
                is_t = lcodes == tgt_codes[0]
                for tc in tgt_codes[1:]:
                    is_t |= lcodes == tc
            else:
                is_t = np.zeros(len(df), dtype=bool)
        else:
            is_t = (lab == "target").to_numpy(dtype=bool, na_value=False)
        sub = df[cols] if is_t.all() else df.loc[is_t, cols]
    else:
        sub = df[cols]
    sub = sub.drop_duplicates().astype(str)
    rows = {}
    for prot, *vals in sub.itertuples(index=False):
        if not prot or not any(v.strip() for v in vals):
            continue
        row = rows.setdefault(prot, {c: "" for c in ANNOTATION_COLUMNS})
        for c, v in zip(ANNOTATION_COLUMNS, vals):
            row[c] = join_unique(_tokens(row[c]) + _tokens(v))
    return rows


def embed_annotations(df, precursors_path):
    """The library read into `df` from `precursors_path`, with its protein annotations in its
    columns: as it is when it carries them; else with columns taken from the side table beside
    it (a library imported before the columns existed), a decoy row taking its target's
    values; else unchanged. Returns (df, how), how being `columns`, `side table` or `none`,
    and says which."""
    if has_annotation_columns(df.columns):
        print("protein annotations: carried in the library's protein_ids, protein_names and "
              "genes columns", flush=True)
        return df, "columns"
    side = read_protein_annotations(annotations_path(precursors_path))
    if side:
        print(f"protein annotations: {len(side)} protein entr(ies) from "
              f"{annotations_path(precursors_path)}, written into the output library's columns",
              flush=True)
        return annotate_precursors(df, side), "side table"
    print("protein annotations: none in the input library (no protein_ids, protein_names and "
          "genes columns, no protein_annotations.parquet beside it); a search will warn",
          flush=True)
    return df, "none"


def retire_side_table(src_precursors, dst_precursors) -> None:
    """After a helper wrote a library at `dst_precursors` from the one at `src_precursors`:
    remove a `protein_annotations.parquet` beside the output that is not the input's own. It
    belongs to another library, and the engine reads it beside a library without annotation
    columns. The output carries its annotations in its columns (`embed_annotations`), so no
    side table is written for it."""
    import os

    src, dst = annotations_path(src_precursors), annotations_path(dst_precursors)
    if os.path.normcase(os.path.abspath(src)) == os.path.normcase(os.path.abspath(dst)):
        return
    if os.path.isfile(dst):
        os.remove(dst)
        print(f"protein annotations: removed {dst}, left by another library (the output "
              f"library carries its annotations in its columns)", flush=True)


def fasta_annotations(path) -> dict:
    """The annotation of every protein of a FASTA, keyed by its header's first word (what
    `mumdia digest` writes as the protein), as `digest` writes them
    (`protein_annotations::from_fasta_header`): the accession and entry name of a
    `db|ACCESSION|ENTRY_NAME` word, else the word as the accession; the gene from `GN=`; the
    description before ` OS=`. The first header of a repeated key wins."""
    rows = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.startswith(">"):
                continue
            header = line[1:].strip()
            words = header.split()
            if not words:
                continue
            key = words[0]
            rest = header[len(key):].strip()
            acc, name = uniprot_fields(key)
            gene = next((w[3:] for w in rest.split() if w.startswith("GN=")), "")
            if rest.startswith("OS="):
                desc = ""
            else:
                i = rest.find(" OS=")
                desc = rest if i < 0 else rest[:i].strip()
            rows.setdefault(key, {"protein_ids": acc, "protein_names": name, "genes": gene,
                                  "description": desc})
    return rows


def fasta_index(rows) -> dict:
    """token -> FASTA key: each header's first word, its accession and its entry name, the
    first header to give a token winning it."""
    index = {}
    for key, r in rows.items():
        for token in (key, r["protein_ids"], r["protein_names"]):
            if token:
                index.setdefault(token, key)
    return index


def complete_from_fasta(table, keys, fasta_rows, index) -> int:
    """Fill, for every protein key in `keys`, each annotation the table `table` leaves empty
    from the FASTA proteins its tokens name: the key's `;`-separated members and the
    accessions the table already gives it, each matched as a header's first word, its
    accession or its entry name (a `db|ACCESSION|NAME` token also by its accession). A value
    the table gives is kept as it is. Changes `table` in place; returns how many keys gained
    a value."""
    filled = 0
    for key in keys:
        row = table.get(key, {})
        tokens = _tokens(key) + _tokens(row.get("protein_ids", ""))
        hits = []
        for t in tokens:
            t = t.strip()
            k = index.get(t) or index.get(uniprot_fields(t)[0])
            if k is not None and k not in hits:
                hits.append(k)
        if not hits:
            continue
        gained = False
        for c in ANNOTATION_COLUMNS:
            if row.get(c, ""):
                continue
            v = join_unique(t for k in hits for t in _tokens(fasta_rows[k][c]))
            if v:
                row[c] = v
                gained = True
        if gained:
            table[key] = {c: row.get(c, "") for c in ANNOTATION_COLUMNS}
            filled += 1
    return filled
