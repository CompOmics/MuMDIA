"""Mokapot rescorer sidecar (docs/13_sidecars.md).

Usage:
    python mokapot_worker.py <input.pin|input.parquet|input.raw.json> <output.parquet>

Reads a Percolator PIN, binary Parquet handoff, or raw float32 handoff, runs
mokapot.brew, and writes the flat row ID in the legacy `candidate_id` column plus
mokapot score and q-value. SpecId is `psm_<flat_row_id>` so library candidate IDs
may safely repeat across runs. Run with an env that has mokapot + pyarrow
(py312_mumdia).

Model is env-switchable so the linear-vs-NN A/B needs no code edit:
    MUMDIA_RESCORE_MODEL = logreg (default) -> L2 logistic regression (MUMDIA_LR_C,
                                               MUMDIA_LR_MAX_ITER)
                         = nn             -> sklearn MLPClassifier in mokapot.Model
                         = xgb            -> XGBClassifier (MUMDIA_XGB_TREES, _DEPTH,
                                               _LR, _JOBS)
                         = percolator     -> mokapot's default linear model
NN hyperparameters (only read when MODEL=nn):
    MUMDIA_NN_HIDDEN     = "128,64,64,32"  comma-separated hidden layer sizes
    MUMDIA_NN_SOLVER     = "adam"    adam scales to large PSM sets; lbfgs is more
                                     reproducible but memory-heavy here
    MUMDIA_NN_MAX_ITER   = "200"     NN epochs per fit
    MUMDIA_NN_ALPHA      = "1e-4"    L2 penalty
    MUMDIA_BREW_ITERS    = "20"      mokapot semi-supervised iterations (Model.max_iter)

Determinism note (docs/14_build_test_deploy_gotchas.md): NN training is only
approximately reproducible. random_state/rng are pinned to 0, but with solver=adam
and BLAS threading the scores can drift slightly run to run. Use solver=lbfgs + a
single BLAS thread for the closest thing to bit-exact.
"""

from __future__ import annotations

# Keep top-level imports pure stdlib (+ _torch_threads, which is pure stdlib) so
# BLAS/OpenMP thread env vars are pinned in main() BEFORE numpy/pyarrow/pandas/
# mokapot/sklearn/xgboost initialize their thread pools.
import contextlib
import ctypes
import gc
import gzip
import json
import logging
import mmap
import os
import sys

import _torch_threads

_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

_RAW_HANDOFF_FORMAT = "mumdia-raw-f32"
_RAW_HANDOFF_VERSIONS = (1, 2)
_SPECID_CHUNK_ROWS = 2_000_000
_OUT_CHUNK_ROWS = 2_000_000


def _pin_thread_env(threads: int) -> int:
    """Unconditionally pin BLAS/OpenMP thread env vars to `max(1, int(threads))`."""
    n = max(1, int(threads))
    val = str(n)
    for var in _THREAD_ENV_VARS:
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


def _cgroup_v2_available_bytes(
    proc_cgroup: str = "/proc/self/cgroup",
    cgroup_root: str = "/sys/fs/cgroup",
) -> int | None:
    """Tightest cgroup v2 memory headroom walking `/proc/self/cgroup` then root."""
    dirs: list[str] = []
    try:
        with open(proc_cgroup, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("0::"):
                    rel = line[3:].strip().lstrip("/")
                    cur = os.path.normpath(os.path.join(cgroup_root, rel)) if rel else cgroup_root
                    root_norm = os.path.normpath(cgroup_root)
                    while True:
                        dirs.append(cur)
                        if cur == root_norm:
                            break
                        parent = os.path.dirname(cur)
                        if parent == cur or not parent.startswith(root_norm):
                            break
                        cur = parent
                    break
    except OSError:
        pass
    if cgroup_root not in dirs:
        dirs.append(cgroup_root)

    best: int | None = None
    for d in dirs:
        cg_max = _read_int_file(os.path.join(d, "memory.max"))
        if cg_max is not None and cg_max > 0:
            cg_cur = _read_int_file(os.path.join(d, "memory.current"))
            if cg_cur is not None and cg_cur >= 0:
                avail = max(0, cg_max - cg_cur)
                best = avail if best is None else min(best, avail)
    return best


def _available_ram_bytes() -> int | None:
    """Physical RAM currently available in bytes, or None if unavailable. Never raises."""
    try:
        if sys.platform == "win32":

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

        host_avail: int | None = None
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        host_avail = int(line.split()[1]) * 1024
                        break
        except (OSError, ValueError, IndexError):
            host_avail = None

        cg_avail = _cgroup_v2_available_bytes()
        if cg_avail is None:
            cg_max = _read_int_file("/sys/fs/cgroup/memory/memory.limit_in_bytes")
            if cg_max is not None and 0 < cg_max < (1 << 60):
                cg_cur = _read_int_file("/sys/fs/cgroup/memory/memory.usage_in_bytes")
                if cg_cur is not None and cg_cur >= 0:
                    cg_avail = max(0, cg_max - cg_cur)

        if host_avail is not None and cg_avail is not None:
            return min(host_avail, cg_avail)
        return host_avail if host_avail is not None else cg_avail
    except Exception:  # noqa: BLE001 - best-effort sizing; never fatal
        return None


def _resolve_total_threads(
    phys_cores: int | None = None, omp_env: str | None = None
) -> int:
    """Resolve total CPU budget capped at physical cores and positive OMP_NUM_THREADS."""
    if phys_cores is not None and int(phys_cores) > 0:
        phys = int(phys_cores)
    else:
        phys = _torch_threads.physical_cores()[0] or os.cpu_count() or 1
    if omp_env is not None:
        try:
            parsed = int(str(omp_env).strip())
        except ValueError:
            parsed = 0
        if parsed > 0:
            return max(1, min(phys, parsed))
    return max(1, phys)


def _resolve_blas_threads(workers: int, total_threads: int) -> int:
    """Divide total CPU budget across concurrent fold workers (floor 1)."""
    return max(1, int(total_threads) // max(1, int(workers)))


def _resolve_workers(requested, folds, kind, matrix_bytes, avail_bytes):
    """Cap mokapot fold workers by model internal parallelism and free RAM."""
    w = max(1, min(max(1, int(requested)), max(1, int(folds))))
    if kind in ("xgb", "xgboost"):
        return 1, "xgb parallelizes internally via OpenMP"
    if w > 1 and avail_bytes is not None and matrix_bytes > 0:
        # Base psms.data is 1.0x; each concurrent fold thread holds ~(2/3) slice +
        # StandardScaler copy + shuffled/samples (~1.5x matrix_bytes per worker).
        # With max_workers=1, mokapot.brew also keeps train_sets as a lazy generator.
        headroom = max(0.0, float(avail_bytes) - float(matrix_bytes))
        fit = max(1, int(headroom // (1.5 * float(matrix_bytes))))
        if fit < w:
            return fit, (
                f"memory cap ({matrix_bytes / (1 << 30):.2f} GiB matrix, "
                f"{avail_bytes / (1 << 30):.2f} GiB free)"
            )
    return w, None


def _estimate_input_matrix_bytes(pin_path: str) -> int:
    """Pure-stdlib pre-import estimate of the loaded feature matrix size in bytes."""
    lower = str(pin_path).lower()
    try:
        if lower.endswith(".raw.json"):
            with open(pin_path, encoding="utf-8") as fh:
                meta = json.load(fh)
            return max(0, int(meta["rows"]) * len(meta["features"]) * 4)
        if lower.endswith(".parquet") or lower.endswith(".pq"):
            return max(0, int(os.path.getsize(pin_path) * 1.4))

        file_size = os.path.getsize(pin_path)
        is_gz = lower.endswith(".gz")
        opener = gzip.open if is_gz else open
        with opener(pin_path, "rt", encoding="utf-8", errors="replace") as fh:
            header = fh.readline()
            if not header:
                return 0
            ncols = len(header.split("\t"))
            nf = max(1, ncols - 7)
            sample_bytes = 0
            sample_lines = 0
            for _ in range(64):
                line = fh.readline()
                if not line:
                    break
                sample_bytes += len(line.encode("utf-8", errors="replace"))
                sample_lines += 1
        if sample_lines == 0 or sample_bytes == 0:
            return 0
        mean_line_bytes = sample_bytes / sample_lines
        est_rows = (file_size * (3.5 if is_gz else 1.0)) / mean_line_bytes
        return max(0, int(est_rows) * nf * 8)
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def make_model(mokapot, workers=1, total_threads=None):
    """Build the mokapot model selected by MUMDIA_RESCORE_MODEL (default: logreg)."""
    kind = os.environ.get("MUMDIA_RESCORE_MODEL", "logreg").lower()
    brew_iters = int(os.environ.get("MUMDIA_BREW_ITERS", "20"))
    # rescore.train_fdr, which the engine passes; 0.01 is mokapot's own default.
    train_fdr = float(os.environ.get("MUMDIA_NN_TRAIN_FDR", "0.01"))
    if kind in ("percolator", "linear", "svm"):
        # mokapot's default (grid-searched linear SVM), as brew builds it for model=None.
        return mokapot.PercolatorModel(train_fdr=train_fdr)
    if kind in ("logreg", "logistic", "lr"):
        # L2 logistic regression: fast, convex, and near-ties the NN on
        # decoy-trained data (the NN only pulls ahead on real/entrapment negatives).
        from sklearn.linear_model import LogisticRegression

        net = LogisticRegression(
            C=float(os.environ.get("MUMDIA_LR_C", "1.0")),
            max_iter=int(os.environ.get("MUMDIA_LR_MAX_ITER", "1000")),
            random_state=0,
        )
        # scaler=None -> StandardScaler (features are on mixed scales).
        return mokapot.Model(net, train_fdr=train_fdr, max_iter=brew_iters, rng=0)
    if kind in ("xgb", "xgboost"):
        # Gradient-boosted trees: nonlinear, captures feature interactions the
        # linear models miss. Used as the second stage after a cheap prefilter,
        # where the reduced PSM count keeps it tractable. Hist tree method +
        # capped depth/estimators for speed on millions of PSMs.
        from xgboost import XGBClassifier

        req_jobs = int(os.environ.get("MUMDIA_XGB_JOBS", "0"))
        xgb_total = req_jobs if req_jobs > 0 else (total_threads or _resolve_total_threads())
        n_jobs = max(1, int(xgb_total) // max(1, int(workers)))
        net = XGBClassifier(
            n_estimators=int(os.environ.get("MUMDIA_XGB_TREES", "200")),
            max_depth=int(os.environ.get("MUMDIA_XGB_DEPTH", "6")),
            learning_rate=float(os.environ.get("MUMDIA_XGB_LR", "0.1")),
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            n_jobs=n_jobs,
            eval_metric="logloss",
            random_state=0,
        )
        # scaler="as-is" uses mokapot.model.DummyScaler (zero-copy); trees do not
        # benefit from standardization and avoiding StandardScaler saves full copies.
        return mokapot.Model(
            net, scaler="as-is", train_fdr=train_fdr, max_iter=brew_iters, rng=0
        )
    if kind != "nn":
        raise ValueError(
            f"unknown MUMDIA_RESCORE_MODEL={kind!r} (want nn|logreg|xgb|percolator)"
        )

    from sklearn.neural_network import MLPClassifier

    hidden = tuple(
        int(x)
        for x in os.environ.get("MUMDIA_NN_HIDDEN", "128,64,64,32").split(",")
        if x
    )
    net = MLPClassifier(
        hidden_layer_sizes=hidden,
        activation="relu",
        solver=os.environ.get("MUMDIA_NN_SOLVER", "adam"),
        alpha=float(os.environ.get("MUMDIA_NN_ALPHA", "1e-4")),
        max_iter=int(os.environ.get("MUMDIA_NN_MAX_ITER", "200")),
        early_stopping=True,
        n_iter_no_change=30,
        random_state=0,
    )
    # scaler=None -> StandardScaler (the NN needs standardized inputs). Model.max_iter
    # is mokapot's semi-supervised iteration count, not the NN's epochs.
    return mokapot.Model(net, train_fdr=train_fdr, max_iter=brew_iters, rng=0)


def _col_to_numpy(col):
    """Convert an Arrow Column/ChunkedArray to numpy (PyArrow 11 + 25 safe)."""
    if hasattr(col, "combine_chunks"):
        col = col.combine_chunks()
    return col.to_numpy(zero_copy_only=False)


def _parse_canonical_specid_array(arr, pa, pc):
    """Parse Arrow string array of `'psm_<digits>'` to int64 numpy, or return None."""
    if arr.null_count > 0:
        return None
    if len(arr) == 0:
        import numpy as np

        return np.empty(0, dtype=np.int64)
    starts = pc.starts_with(arr, "psm_")
    if not bool(pc.all(pc.fill_null(starts, False)).as_py()):
        return None
    # Explicit stop=1<<30 avoids PyArrow 11 crash ("Negative buffer resize").
    tail = pc.utf8_slice_codeunits(arr, 4, 1 << 30)
    is_dig = pc.and_(pc.greater(pc.utf8_length(tail), 0), pc.utf8_is_digit(tail))
    if not bool(pc.all(pc.fill_null(is_dig, False)).as_py()):
        return None
    try:
        return pc.cast(tail, pa.int64()).to_numpy(zero_copy_only=False)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError, OverflowError, ValueError):
        return None


def _parse_specid_column_for_df(col, pa, pc, np):
    """Convert Arrow SpecId column to uint32 if all canonical `'psm_<digits>'`, else strings."""
    n = len(col)
    if n == 0:
        return np.empty(0, dtype=np.uint32)
    if pa.types.is_integer(col.type) and col.null_count == 0:
        vals = _col_to_numpy(col)
        if int(vals.min()) >= 0 and int(vals.max()) <= 0xFFFF_FFFF:
            return vals.astype(np.uint32, copy=False)
        return vals
    if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
        parts = []
        canon = True
        for s0 in range(0, n, _SPECID_CHUNK_ROWS):
            s1 = min(n, s0 + _SPECID_CHUNK_ROWS)
            chunk = col.slice(s0, s1 - s0).combine_chunks()
            parsed = _parse_canonical_specid_array(chunk, pa, pc)
            if (
                parsed is None
                or (parsed.size > 0 and (int(parsed.min()) < 0 or int(parsed.max()) > 0xFFFF_FFFF))
            ):
                canon = False
                break
            parts.append(parsed.astype(np.uint32, copy=False))
        if canon:
            return parts[0] if len(parts) == 1 else np.concatenate(parts)
        del parts
    return _col_to_numpy(col)


def _extract_specid_keys(series, chunk_rows=_SPECID_CHUNK_ROWS):
    """Extract `(ids, is_canonical)` from a SpecId Series/array in bounded chunks."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    n = len(series)
    if n == 0:
        return np.empty(0, dtype=np.int64), True

    dtype = getattr(series, "dtype", None)
    if isinstance(dtype, np.dtype) and np.issubdtype(dtype, np.integer):
        return np.asarray(series, dtype=np.int64), True

    chunk_rows = max(1, int(chunk_rows))
    parts = []
    is_canon = True
    is_nd = isinstance(series, np.ndarray)
    for s0 in range(0, n, chunk_rows):
        s1 = min(n, s0 + chunk_rows)
        sub = series[s0:s1] if is_nd or not hasattr(series, "iloc") else series.iloc[s0:s1]
        try:
            arr = pa.array(sub, type=pa.string())
        except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError):
            is_canon = False
            break
        parsed = _parse_canonical_specid_array(arr, pa, pc)
        if parsed is None:
            is_canon = False
            break
        parts.append(parsed)

    if is_canon:
        return (parts[0] if len(parts) == 1 else np.concatenate(parts)), True

    del parts
    out = np.empty(n, dtype=object)
    for s0 in range(0, n, chunk_rows):
        s1 = min(n, s0 + chunk_rows)
        sub = series[s0:s1] if is_nd or not hasattr(series, "iloc") else series.iloc[s0:s1]
        out[s0:s1] = [str(x) for x in sub]
    return out, False


def _attach_pin_meta_columns(df, mt, schema_map, pa, pc, np):
    """Attach canonical PIN metadata columns from Arrow table `mt` onto `df`."""
    df["SpecId"] = _parse_specid_column_for_df(mt.column(schema_map["specid"]), pa, pc, np)
    df["Label"] = _col_to_numpy(mt.column(schema_map["label"])) == 1
    df["ScanNr"] = _col_to_numpy(mt.column(schema_map["scannr"]))
    df["Peptide"] = _col_to_numpy(mt.column(schema_map["peptide"]))
    if "proteins" in schema_map:
        df["Proteins"] = _col_to_numpy(mt.column(schema_map["proteins"]))
    if "expmass" in schema_map:
        df["ExpMass"] = _col_to_numpy(mt.column(schema_map["expmass"]))
    if "calcmass" in schema_map:
        df["CalcMass"] = _col_to_numpy(mt.column(schema_map["calcmass"]))

    spectrum_cols = ["ScanNr"]
    if "expmass" in schema_map:
        spectrum_cols.append("ExpMass")
    protein_col = "Proteins" if "proteins" in schema_map else None
    return spectrum_cols, protein_col


def _load_psm_dataset(pin_path, mokapot):
    """Load `.raw.json`, `.parquet`/`.pq`, or text `.pin` into a LinearPsmDataset."""
    lower = str(pin_path).lower()
    if not (
        lower.endswith(".raw.json")
        or lower.endswith(".parquet")
        or lower.endswith(".pq")
    ):
        return mokapot.read_pin(pin_path)

    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    if lower.endswith(".raw.json"):
        with open(pin_path, encoding="utf-8") as fh:
            info = json.load(fh)
        if info.get("format") != _RAW_HANDOFF_FORMAT:
            raise ValueError(
                f"{pin_path} is not a raw rescore handoff "
                f"(format {info.get('format')!r}, expected {_RAW_HANDOFF_FORMAT!r})"
            )
        if info.get("version") not in _RAW_HANDOFF_VERSIONS:
            raise ValueError(
                f"{pin_path} is raw handoff version {info.get('version')!r}; "
                f"this worker reads versions {_RAW_HANDOFF_VERSIONS}"
            )
        version = int(info["version"])
        base = os.path.dirname(os.path.abspath(pin_path))
        feat_file = os.path.join(base, info["features_file"])
        meta_file = os.path.join(base, info["metadata_file"])
        rows = int(info["rows"])
        feat_cols = list(info["features"])
        nf = len(feat_cols)

        mm = np.load(feat_file, mmap_mode="r")
        try:
            if (
                mm.ndim != 2
                or mm.shape != (rows, nf)
                or mm.dtype != np.dtype("<f4")
                or not mm.flags.c_contiguous
            ):
                raise ValueError(
                    f"{feat_file}: expected a C-order little-endian float32 matrix "
                    f"of {rows} x {nf}, found {mm.dtype.str} {mm.shape}"
                )
            # Fortran-order float32 is zero-copy in both pandas 1.5.3 and 3.0.5.
            X = np.empty((rows, nf), dtype=np.float32, order="F")
            raw_mm = getattr(mm, "_mmap", None)
            dontneed = (
                getattr(mmap, "MADV_DONTNEED", None)
                if raw_mm is not None and hasattr(raw_mm, "madvise")
                else None
            )
            page_size = getattr(mmap, "PAGESIZE", 4096)
            base_off = int(getattr(mm, "offset", 0))
            mm_len = len(raw_mm) if raw_mm is not None else 0
            row_bytes = nf * 4
            chunk_rows = 65_536
            for r0 in range(0, rows, chunk_rows):
                r1 = min(rows, r0 + chunk_rows)
                X[r0:r1, :] = mm[r0:r1, :]
                if dontneed is not None and row_bytes > 0:
                    start = (
                        (base_off + r0 * row_bytes + page_size - 1) // page_size
                    ) * page_size
                    end = ((base_off + r1 * row_bytes) // page_size) * page_size
                    if 0 <= start < end <= mm_len:
                        try:
                            raw_mm.madvise(dontneed, start, end - start)
                        except (OSError, ValueError, BufferError):
                            pass
        finally:
            raw_mm = getattr(mm, "_mmap", None)
            if raw_mm is not None:
                with contextlib.suppress(Exception):
                    raw_mm.close()
            del mm

        with pq.ParquetFile(meta_file) as mpf:
            meta_rows = int(mpf.metadata.num_rows)
            if meta_rows != rows:
                raise RuntimeError(
                    f"raw handoff row mismatch: {meta_rows} metadata rows, {rows} feature rows"
                )
            df = pd.DataFrame(X, columns=feat_cols, copy=False)
            if version == 2:
                meta_names = mpf.schema_arrow.names
                if "Label" not in meta_names or "fold_key" not in meta_names:
                    raise ValueError(
                        f"{meta_file}: raw handoff v2 metadata must contain "
                        f"'Label' and 'fold_key', found {meta_names}"
                    )
                mt = mpf.read(columns=["Label", "fold_key"])
                labels = _col_to_numpy(mt.column("Label")) == 1
                fold_key = _col_to_numpy(mt.column("fold_key")).astype(
                    np.uint32, copy=False
                )
                del mt
                pa.default_memory_pool().release_unused()
                df["SpecId"] = np.arange(rows, dtype=np.uint32)
                df["ScanNr"] = np.arange(rows, dtype=np.int32)
                df["Label"] = labels
                df["Peptide"] = fold_key
                return mokapot.LinearPsmDataset(
                    psms=df,
                    target_column="Label",
                    spectrum_columns=["ScanNr"],
                    peptide_column="Peptide",
                    protein_column=None,
                    feature_columns=feat_cols,
                    copy_data=False,
                )

            schema_names = mpf.schema_arrow.names
            schema_map = {c.lower(): c for c in schema_names}
            for req in ("specid", "label", "scannr", "peptide"):
                if req not in schema_map:
                    raise ValueError(
                        f"{meta_file}: raw handoff v1 metadata missing required column {req!r}"
                    )
            meta_read = [
                schema_map[k]
                for k in ("specid", "label", "scannr", "peptide", "proteins", "expmass", "calcmass")
                if k in schema_map
            ]
            mt = mpf.read(columns=meta_read)
            spectrum_cols, protein_col = _attach_pin_meta_columns(
                df, mt, schema_map, pa, pc, np
            )
            del mt
            pa.default_memory_pool().release_unused()
            return mokapot.LinearPsmDataset(
                psms=df,
                target_column="Label",
                spectrum_columns=spectrum_cols,
                peptide_column="Peptide",
                protein_column=protein_col,
                feature_columns=feat_cols,
                copy_data=False,
            )

    # .parquet / .pq handoff
    with pq.ParquetFile(pin_path) as pf:
        schema_names = pf.schema_arrow.names
        n_rows = int(pf.metadata.num_rows)
        schema_map = {c.lower(): c for c in schema_names}
        for req in ("specid", "label", "scannr", "peptide"):
            if req not in schema_map:
                raise ValueError(
                    f"{pin_path}: parquet handoff missing required column {req!r}"
                )
        meta_keys = (
            "specid",
            "label",
            "scannr",
            "peptide",
            "proteins",
            "expmass",
            "calcmass",
        )
        meta_actual = {schema_map[k] for k in meta_keys if k in schema_map}
        feat_cols = [c for c in schema_names if c not in meta_actual]
        nf = len(feat_cols)

        # Fortran-order float32 is zero-copy in pandas 1.5.3 + 3.0.5 and makes
        # column-wise Parquet filling contiguous.
        X = np.empty((n_rows, nf), dtype=np.float32, order="F")
        off = 0
        for rg in range(pf.num_row_groups):
            rg_rows = int(pf.metadata.row_group(rg).num_rows)
            if rg_rows == 0:
                continue
            if nf > 0:
                tbl = pf.read_row_group(rg, columns=feat_cols)
                for j in range(nf):
                    X[off : off + rg_rows, j] = _col_to_numpy(tbl.column(j)).astype(
                        np.float32, copy=False
                    )
                del tbl
                pa.default_memory_pool().release_unused()
            off += rg_rows

        meta_read = [schema_map[k] for k in meta_keys if k in schema_map]
        mt = pf.read(columns=meta_read)
        df = pd.DataFrame(X, columns=feat_cols, copy=False)
        spectrum_cols, protein_col = _attach_pin_meta_columns(
            df, mt, schema_map, pa, pc, np
        )
        del mt
        pa.default_memory_pool().release_unused()
        return mokapot.LinearPsmDataset(
            psms=df,
            target_column="Label",
            spectrum_columns=spectrum_cols,
            peptide_column="Peptide",
            protein_column=protein_col,
            feature_columns=feat_cols,
            copy_data=False,
        )


def _score_col(df):
    for c in ("mokapot score", "score"):
        if c in df.columns:
            return c
    return next(c for c in df.columns if "score" in c.lower())


def _as_string_object_array(ids, is_canonical, np):
    if not is_canonical:
        return ids
    return np.array([f"psm_{int(x)}" for x in ids], dtype=object)


def _align_oof_scores(
    pin_ids,
    pin_canonical,
    ddf_ids,
    ddf_canon,
    ddf_scores,
    tdf_ids,
    tdf_canon,
    tdf_scores,
):
    """Align held-out decoy & target scores back to PIN row order without Python dicts.

    Returns `(cids: uint32[N], scores: float64[N])`. Raises RuntimeError on any
    missing, extra, duplicate, out-of-range, or non-finite entry.
    """
    import numpy as np

    ddf_scores = np.asarray(ddf_scores, dtype=np.float64)
    tdf_scores = np.asarray(tdf_scores, dtype=np.float64)
    n = len(pin_ids)

    if ddf_ids.size != ddf_scores.size or tdf_ids.size != tdf_scores.size:
        raise RuntimeError(
            "OOF confidence tables do not exactly cover the PIN: id/score length mismatch"
        )

    if pin_canonical and ddf_canon and tdf_canon:
        is_contig = n == 0 or (
            int(pin_ids[0]) == 0
            and int(pin_ids[-1]) == n - 1
            and (n == 1 or bool(np.all(pin_ids[1:] == pin_ids[:-1] + 1)))
        )
        if is_contig:
            if n == 0:
                if ddf_ids.size or tdf_ids.size:
                    raise RuntimeError(
                        "OOF confidence tables do not exactly cover the PIN: "
                        f"rows=0 unique_scores={ddf_ids.size + tdf_ids.size} missing=0 "
                        f"extra={ddf_ids.size + tdf_ids.size}"
                    )
                return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.float64)

            # Fast path: 9N bytes total (float64 scores + uint8 seen flags).
            scores = np.full(n, np.nan, dtype=np.float64)
            seen = np.zeros(n, dtype=np.uint8)
            for ids_part, vals_part in ((ddf_ids, ddf_scores), (tdf_ids, tdf_scores)):
                if ids_part.size == 0:
                    continue
                if int(ids_part.min()) < 0 or int(ids_part.max()) >= n:
                    raise RuntimeError(
                        "OOF confidence tables do not exactly cover the PIN: "
                        f"rows={n} contains out-of-range SpecId"
                    )
                prev = int(seen.sum())
                seen[ids_part] = 1
                added = int(seen.sum()) - prev
                if added != int(ids_part.size):
                    raise RuntimeError(
                        "OOF confidence tables do not exactly cover the PIN: "
                        f"rows={n} duplicate_rows={int(ids_part.size) - added}"
                    )
                scores[ids_part] = vals_part
            covered = int(seen.sum())
            if covered != n:
                raise RuntimeError(
                    "OOF confidence tables do not exactly cover the PIN: "
                    f"rows={n} unique_scores={covered} missing={n - covered} extra=0"
                )
            if not bool(np.isfinite(scores).all()):
                raise RuntimeError("OOF confidence tables contain non-finite scores")
            del seen
            return pin_ids.astype(np.uint32, copy=False), scores

        # Fallback 1: canonical numeric IDs, non-contiguous/shuffled/sparse.
        if ddf_ids.size and tdf_ids.size:
            ret_ids = np.concatenate((ddf_ids, tdf_ids))
            ret_vals = np.concatenate((ddf_scores, tdf_scores))
        elif ddf_ids.size:
            ret_ids, ret_vals = ddf_ids, ddf_scores
        else:
            ret_ids, ret_vals = tdf_ids, tdf_scores

        if ret_ids.size != n:
            raise RuntimeError(
                "OOF confidence tables do not exactly cover the PIN: "
                f"rows={n} returned={ret_ids.size}"
            )
        pin_ord = np.argsort(pin_ids)
        ret_ord = np.argsort(ret_ids)
        pin_sorted = pin_ids[pin_ord]
        ret_sorted = ret_ids[ret_ord]
        if pin_sorted.size > 1 and not bool(np.all(pin_sorted[1:] != pin_sorted[:-1])):
            raise RuntimeError(
                "OOF confidence tables do not exactly cover the PIN: duplicate PIN SpecId"
            )
        if not np.array_equal(pin_sorted, ret_sorted):
            raise RuntimeError(
                "OOF confidence tables do not exactly cover the PIN: "
                f"rows={n} unique_scores={ret_ids.size} id mismatch"
            )
        scores = np.empty(n, dtype=np.float64)
        scores[pin_ord] = ret_vals[ret_ord]
        if not bool(np.isfinite(scores).all()):
            raise RuntimeError("OOF confidence tables contain non-finite scores")
        if n > 0 and (int(pin_sorted[0]) < 0 or int(pin_sorted[-1]) > 0xFFFF_FFFF):
            raise RuntimeError("OOF confidence tables contain SpecId outside uint32 range")
        return pin_ids.astype(np.uint32, copy=False), scores

    # Fallback 2: arbitrary non-"psm_" string SpecIds (lossless full-string match).
    pin_str = _as_string_object_array(pin_ids, pin_canonical, np)
    ddf_str = _as_string_object_array(ddf_ids, ddf_canon, np)
    tdf_str = _as_string_object_array(tdf_ids, tdf_canon, np)
    if ddf_str.size and tdf_str.size:
        ret_str = np.concatenate((ddf_str, tdf_str))
        ret_vals = np.concatenate((ddf_scores, tdf_scores))
    elif ddf_str.size:
        ret_str, ret_vals = ddf_str, ddf_scores
    else:
        ret_str, ret_vals = tdf_str, tdf_scores

    if ret_str.size != n:
        raise RuntimeError(
            "OOF confidence tables do not exactly cover the PIN: "
            f"rows={n} returned={ret_str.size}"
        )
    pin_ord = np.argsort(pin_str, kind="mergesort")
    ret_ord = np.argsort(ret_str, kind="mergesort")
    pin_sorted = pin_str[pin_ord]
    ret_sorted = ret_str[ret_ord]
    if n > 1 and not bool(np.all(pin_sorted[1:] != pin_sorted[:-1])):
        raise RuntimeError(
            "OOF confidence tables do not exactly cover the PIN: duplicate PIN SpecId"
        )
    if n > 0 and not np.array_equal(pin_sorted, ret_sorted):
        raise RuntimeError(
            "OOF confidence tables do not exactly cover the PIN: "
            f"rows={n} unique_scores={ret_str.size} id mismatch"
        )
    scores = np.empty(n, dtype=np.float64)
    scores[pin_ord] = ret_vals[ret_ord]
    if not bool(np.isfinite(scores).all()):
        raise RuntimeError("OOF confidence tables contain non-finite scores")

    cids = np.empty(n, dtype=np.uint32)
    for s0 in range(0, n, _SPECID_CHUNK_ROWS):
        s1 = min(n, s0 + _SPECID_CHUNK_ROWS)
        vals = []
        for s in pin_str[s0:s1]:
            v = int(s.rsplit("_", 1)[-1])
            if v < 0 or v > 0xFFFF_FFFF:
                raise RuntimeError(f"SpecId tail {v} outside uint32 range")
            vals.append(v)
        cids[s0:s1] = vals
    return cids, scores


def _write_output_parquet(out_path, cids, scores, chunk_rows=_OUT_CHUNK_ROWS):
    """Stream `(candidate_id: uint32, score: float64, q_value: float64)` atomically."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from _lib_io import atomic_output

    n = len(cids)
    if n != len(scores):
        raise RuntimeError(f"specid/score length mismatch: {n} vs {len(scores)}")
    schema = pa.schema(
        [
            ("candidate_id", pa.uint32()),
            ("score", pa.float64()),
            ("q_value", pa.float64()),
        ]
    )
    cids = np.asarray(cids, dtype=np.uint32)
    scores = np.asarray(scores, dtype=np.float64)
    chunk_rows = max(1, int(chunk_rows))
    zeros = np.zeros(min(n, chunk_rows), dtype=np.float64)
    with atomic_output(out_path) as tmp:
        with pq.ParquetWriter(tmp, schema, compression="snappy") as writer:
            if n == 0:
                writer.write_table(
                    pa.table(
                        {
                            "candidate_id": pa.array([], type=pa.uint32()),
                            "score": pa.array([], type=pa.float64()),
                            "q_value": pa.array([], type=pa.float64()),
                        },
                        schema=schema,
                    )
                )
            else:
                for s0 in range(0, n, chunk_rows):
                    s1 = min(n, s0 + chunk_rows)
                    k = s1 - s0
                    tbl = pa.table(
                        {
                            "candidate_id": pa.array(cids[s0:s1], type=pa.uint32()),
                            "score": pa.array(scores[s0:s1], type=pa.float64()),
                            "q_value": pa.array(zeros[:k], type=pa.float64()),
                        },
                        schema=schema,
                    )
                    writer.write_table(tbl)
                    del tbl
                    pa.default_memory_pool().release_unused()


def main():
    pin_path, out_path = sys.argv[1], sys.argv[2]

    kind = os.environ.get("MUMDIA_RESCORE_MODEL", "logreg").lower()
    # rescore.folds and rescore.train_fdr, which the engine passes (3 and 0.01 are
    # mokapot's defaults). The semi-supervised iterations are MUMDIA_BREW_ITERS, not
    # rescore.num_iter; the engine's report records the count used.
    folds = int(os.environ.get("MUMDIA_NN_FOLDS", "3"))
    # Parallelize the cross-validation folds (mokapot default max_workers=1 runs
    # them serially, which dominates the runtime). Thread-based (require=sharedmem),
    # capped by model parallelism and free RAM so concurrent folds never OOM.
    req_workers = int(os.environ.get("MUMDIA_MOKAPOT_WORKERS", "3"))
    omp_env = os.environ.get("OMP_NUM_THREADS")

    est_matrix_bytes = _estimate_input_matrix_bytes(pin_path)
    workers, workers_why = _resolve_workers(
        req_workers, folds, kind, est_matrix_bytes, _available_ram_bytes()
    )
    total_threads = _resolve_total_threads(omp_env=omp_env)
    blas_threads = _resolve_blas_threads(workers, total_threads)
    # Pin BLAS/OpenMP thread pools BEFORE numpy/pyarrow/pandas/mokapot import.
    _pin_thread_env(blas_threads)

    # Surface mokapot's brew step logging (fold, iteration, positive counts).
    # Default Python logging level is WARNING, which drops mokapot's INFO records.
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("mokapot").setLevel(logging.INFO)

    import mokapot
    import numpy as np

    psms = _load_psm_dataset(pin_path, mokapot)
    n_rows = len(psms.data)
    n_feats = len(psms._feature_columns)
    feat_itemsize = psms.features.dtypes.iloc[0].itemsize if n_feats > 0 else 4
    actual_matrix_bytes = int(n_rows) * int(n_feats) * int(feat_itemsize)
    tight_workers, tight_why = _resolve_workers(
        req_workers, folds, kind, actual_matrix_bytes, _available_ram_bytes()
    )
    if tight_workers < workers:
        workers = tight_workers
        workers_why = tight_why
    blas_threads = _resolve_blas_threads(workers, total_threads)
    if workers_why is not None:
        logging.getLogger("mokapot_worker").info(
            "mokapot_worker: capping max_workers=%d (requested=%d, blas_threads=%d): %s",
            workers,
            req_workers,
            blas_threads,
            workers_why,
        )

    np.random.seed(0)
    model = make_model(mokapot, workers=workers, total_threads=total_threads)
    test_fdr = float(os.environ.get("MUMDIA_NN_TRAIN_FDR", "0.01"))
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        limiter = contextlib.nullcontext()
    else:
        limiter = threadpool_limits(limits=blas_threads)
    with limiter:
        _results, _models = mokapot.brew(
            psms, model=model, test_fdr=test_fdr, folds=folds, rng=0, max_workers=workers
        )

    # Prefer mokapot's OUT-OF-FOLD scores: brew returns held-out confidence tables
    # (targets in confidence_estimates, decoys in decoy_confidence_estimates), each
    # PSM scored only by the fold that did not train on it. Averaging all fold
    # models over all rows is NOT out-of-fold - 2 of 3 folds trained on each row -
    # and can make nominal q-values anti-conservative. Therefore an unavailable or
    # incomplete confidence table is a hard error; there is deliberately no
    # in-sample fallback.
    pin_ids, pin_canonical = _extract_specid_keys(psms.data["SpecId"])
    del psms, _models
    gc.collect()

    conf = _results[0] if isinstance(_results, (list, tuple)) else _results
    tdf = conf.confidence_estimates["psms"]
    ddf = conf.decoy_confidence_estimates["psms"]
    ddf_ids, ddf_canon = _extract_specid_keys(ddf["SpecId"])
    ddf_scores = np.asarray(ddf[_score_col(ddf)], dtype=np.float64)
    tdf_ids, tdf_canon = _extract_specid_keys(tdf["SpecId"])
    tdf_scores = np.asarray(tdf[_score_col(tdf)], dtype=np.float64)
    del _results, conf, tdf, ddf
    gc.collect()

    cids, scores = _align_oof_scores(
        pin_ids,
        pin_canonical,
        ddf_ids,
        ddf_canon,
        ddf_scores,
        tdf_ids,
        tdf_canon,
        tdf_scores,
    )
    del pin_ids, ddf_ids, ddf_scores, tdf_ids, tdf_scores
    print("mokapot_worker: using complete out-of-fold confidence scores", flush=True)

    _write_output_parquet(out_path, cids, scores)
    model_name = os.environ.get("MUMDIA_RESCORE_MODEL", "logreg")
    print(f"mokapot_worker[{model_name}]: {len(cids)} PSMs rescored (targets+decoys)")


if __name__ == "__main__":
    main()
