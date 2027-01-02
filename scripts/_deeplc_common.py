"""Helpers shared by the DeepLC workers, the IM2Deep worker and the shard recipe.

`deeplc_worker.py` and `deeplc_finetune.py` used to carry these as character-for-character
copies, because neither can import the other: `deeplc_finetune.py`'s module body pins the
OpenMP pools and imports psm_utils. `mh_shard_predict.py` copied the sequence rules for the
same reason (its `uniq` runs without DeepLC), and `im2deep_worker.py` the version parse.

Standard library only at import (pyarrow is imported inside the two Arrow helpers, the
DeepLC internals inside `load_base_model`), so importing it has no load-order constraint of
its own; the workers import it after their torch-backed package all the same, keeping that
package's import first (see `deeplc_worker.py`). Python puts a script's own directory on
`sys.path`, so `from _deeplc_common import ...` resolves wherever the worker is invoked
from, as `_torch_threads` does.
"""

import contextlib
import io
import os
import sys

# The engine's floor (`mumdia_core::constants::MIN_DEEPLC_VERSION`), repeated here because
# `mumdia doctor` cannot see a version that changes under its feet. The base-model
# calibration is only sound from 4.1.1 on (4.0.0a2 memorised anchors: in-sample 15.9 s
# against held-out 195 s residuals), the projection cache needs the factored prediction
# matrix of 4.5.0, and the per-run calibration uses `LatentIRLSCalibration` added in 4.6.0,
# whose own default model was less accurate than the one 4.5.x and 4.6.1 have.
MIN_DEEPLC = (4, 6, 1)

# A bracketed modification, and the dash of a terminal group with it: `[Acetyl]-PEPK` strips
# to `PEPK`. Without the dash the stripped base was `-PEPK`, which is not a standard
# sequence, so every N-terminally modified row was left out of the prediction and kept a
# retention time on another scale.
MOD_RE = r"-?\[[^\]]*\]-?"
# The decoy marker, stripped before prediction so a decoy is predicted on its underlying
# sequence (`deeplc_finetune.base_pf`). Anchored at the start: `replace_substring` would
# strip every occurrence.
DECOY_PREFIX_RE = r"^DECOY_"
# A standard sequence once modifications are stripped. `*` rather than `+` because
# `is_std("")` is true: a bare "DECOY_" row is predicted.
STD_FULL_RE = r"^[ACDEFGHIKLMNPQRSTVWY]*$"


def version_tuple(raw):
    """The leading digits of the first three dot-separated parts, missing parts as 0."""
    parts = []
    for piece in str(raw).split(".")[:3]:
        digits = ""
        for ch in piece:
            if not ch.isdigit():
                break
            digits += ch
        parts.append(int(digits) if digits else 0)
    return tuple(parts + [0] * (3 - len(parts)))


def require_version(module, minimum):
    """Exit when the imported `module` is older than `minimum`, the engine's floor for it."""
    raw = getattr(module, "__version__", None)
    if raw is None:
        try:
            import importlib.metadata as _m

            raw = _m.version(module.__name__)
        except Exception:  # pragma: no cover
            raw = ""
    if version_tuple(raw) < tuple(minimum):
        name = module.__name__
        sys.exit("%s %s is older than the required %d.%d.%d (pip install '%s>=%d.%d.%d')"
                 % (name, raw or "unknown", *minimum, name, *minimum))


def load_base_model():
    """The DeepLC base model, loaded once, or None to let every call load its own.

    `deeplc.predict(batch)` loads the checkpoint from disk on every call, and
    `predict_and_calibrate` twice (once to size its head source, once to predict), so a
    whole-library prediction in 100,000-peptidoform chunks read the model 50 to 100 times.
    `load_model` hands a module instance back unchanged, and prediction runs in eval mode
    under `no_grad`, so passing the one instance gives the same numbers (measured
    bit-identical on 3,002 peptidoforms, DeepLC 4.5.0). The helpers are private DeepLC API
    (present in 4.4.0 and 4.5.0) and the engine sets no DeepLC ceiling, so a release that
    moves, renames or re-signatures them returns None here, with a warning, and every call
    loads its own model as before: slower, same numbers.
    """
    try:
        from deeplc import _model_ops
        from deeplc.core import DEFAULT_MODEL

        return _model_ops.load_model(DEFAULT_MODEL)
    except (ImportError, AttributeError, TypeError) as exc:
        print("WARNING: could not load the DeepLC base model once (%s: %s); every "
              "prediction call loads its own" % (type(exc).__name__, exc), flush=True)
        return None


class _DropBlankProgress(io.TextIOBase):
    """`sys.stdout` with DeepLC's empty progress writes removed.

    DeepLC's prediction loop writes a carriage-return progress indicator that renders as
    nothing when stdout is not a terminal, so every update arrives as a bare `\r\n`.
    Measured on a real library build: 5,697 blank lines from a 2.9M-peptide prediction,
    99% of the entire log. The engine INHERITS a worker's stdout rather than capturing it
    (`sidecar.rs::run_worker`, deliberately, so long-running progress reaches the user
    live), so those lines land in the terminal, in any redirected log file, and in the
    desktop application's run log, where they push the real messages out of view.

    Only segments that are empty once carriage returns and whitespace are stripped get
    dropped. Anything DeepLC actually says still comes through, in order, and stderr --
    where a traceback goes -- is not touched at all. Set `MUMDIA_DEEPLC_RAW_OUTPUT=1` to
    disable the filter when debugging the worker itself.

    `\r` counts as a terminator as well as `\n`: a progress writer that never emits a
    newline would otherwise accumulate in the buffer for the whole run.
    """

    def __init__(self, inner):
        self._inner = inner
        self._buf = ""

    def write(self, s):
        self._buf += s
        while True:
            i = min(
                (p for p in (self._buf.find("\n"), self._buf.find("\r")) if p >= 0),
                default=-1,
            )
            if i < 0:
                break
            line, self._buf = self._buf[:i], self._buf[i + 1 :]
            if line.strip():
                self._inner.write(line + "\n")
                self._inner.flush()
        return len(s)

    def flush(self):
        self._inner.flush()

    def close(self):
        # Whatever is left had no terminator; emit it if it says anything.
        if self._buf.strip():
            self._inner.write(self._buf)
        self._buf = ""
        self._inner.flush()


@contextlib.contextmanager
def quiet_deeplc_progress():
    """Install the filter for the duration of a block, unless disabled by env."""
    if os.environ.get("MUMDIA_DEEPLC_RAW_OUTPUT", "").strip() not in ("", "0"):
        yield
        return
    original = sys.stdout
    proxy = _DropBlankProgress(original)
    sys.stdout = proxy
    try:
        yield
    finally:
        proxy.close()
        sys.stdout = original


def library_bases(peptidoforms):
    """The DECOY_-stripped sequence of every library row, as `deeplc_finetune.base_pf`
    gives it: a leading marker only."""
    import pyarrow.compute as pc

    if not pc.any(pc.starts_with(peptidoforms, "DECOY_")).as_py():
        return peptidoforms
    return pc.replace_substring_regex(peptidoforms, pattern=DECOY_PREFIX_RE, replacement="")


def _standard_base_mask(arr, chunk_size=1_000_000):
    """Return `(mask_pa_bool_or_None, any_dropped)` over `arr` (Array or ChunkedArray).

    Returns `(None, False)` when 100% of rows are standard (including empty arrays) so
    callers skip copying. Runs `MOD_RE` regex replacement only on rows containing `'['`,
    in `chunk_size`-row `pa.Array` slices (using `pc.any`/`pc.all` rather than
    `.true_count`/`.false_count` to avoid a PyArrow 11 Windows access violation).
    Null rows evaluate to `False` (matching `STD_FULL_RE` rejection).
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    if len(arr) == 0:
        return None, False
    raw_chunks = arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]
    keep_parts = []
    any_dropped = False
    false_scalar = pa.scalar(False, pa.bool_())
    for raw in raw_chunks:
        for s in range(0, len(raw), chunk_size):
            ch = raw.slice(s, min(chunk_size, len(raw) - s))
            has_br = pc.match_substring(ch, "[")
            if ch.null_count:
                has_br = pc.fill_null(has_br, false_scalar)
            if pc.any(has_br).as_py():
                no_br = pc.fill_null(
                    pc.match_substring_regex(ch, pattern=STD_FULL_RE), false_scalar
                )
                br_idx = pc.indices_nonzero(has_br)
                br_stripped = pc.replace_substring_regex(
                    ch.take(br_idx), pattern=MOD_RE, replacement=""
                )
                br_ok = pc.fill_null(
                    pc.match_substring_regex(br_stripped, pattern=STD_FULL_RE), false_scalar
                )
                m_np = no_br.to_numpy(zero_copy_only=False).copy()
                m_np[br_idx.to_numpy(zero_copy_only=False)] = br_ok.to_numpy(
                    zero_copy_only=False
                )
                m = pa.array(m_np, type=pa.bool_())
            else:
                m = pc.fill_null(
                    pc.match_substring_regex(ch, pattern=STD_FULL_RE), false_scalar
                )
            if not pc.all(m).as_py():
                any_dropped = True
            keep_parts.append(m)
    if not any_dropped:
        return None, False
    mask = keep_parts[0] if len(keep_parts) == 1 else pa.concat_arrays(keep_parts)
    return mask, True


def filter_standard_bases(uniq, chunk_size=1_000_000):
    """Filter `uniq` to standard-residue sequences; zero-copy return if all qualify."""
    mask, any_dropped = _standard_base_mask(uniq, chunk_size=chunk_size)
    return uniq if not any_dropped else uniq.filter(mask)


def unique_standard_bases(bases):
    """Unique stripped sequences in first-occurrence order, standard residues only.

    What the per-row loop `if b not in seen and is_std(pf)` produced, computed in Arrow so
    a library of 1e7 to 1e8 rows does not become that many Python strings and a set. One
    hash pass over the chunks in order gives the first-occurrence order the per-chunk pass
    gave, without its copies: on a library sorted by m/z a chunk's uniques are nearly all its
    rows, so that pass held the column twice more and was the worker's memory peak (10.9M
    rows: 2.11 GiB against 1.61). Where the uniques could pass the 2 GiB offset limit of
    `string`, which 1e8 rows can, the per-chunk pass widens to large_string before joining.
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    if not bases.chunks:
        return pa.array([], pa.large_string())
    if pa.types.is_large_string(bases.type) or bases.nbytes < 2**31 - 1:
        uniq = pc.unique(bases).cast(pa.large_string())
    else:
        parts = [pc.unique(chunk).cast(pa.large_string()) for chunk in bases.chunks]
        if len(parts) == 1:
            uniq = parts[0]
        else:
            uniq = pc.unique(pa.chunked_array(parts, type=pa.large_string()))
        del parts
    return filter_standard_bases(uniq)


def indexed_standard_bases(bases, lengths=None):
    """Single-pass `(uniq, pos)` via `pc.dictionary_encode`.

    `uniq` is a `pa.large_string()` Array of unique standard sequences in first-occurrence
    order. If `lengths is None`, returns one `np.int32` array of length `len(bases)`.
    If `lengths` is a sequence of band row counts summing to `len(bases)`, writes directly
    into independent per-band `np.int32` arrays (zero monolithic copy or slice views).
    Non-standard and null rows map to `-1`.
    """
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    def _empty():
        empty_u = pa.array([], pa.large_string())
        if lengths is None:
            return empty_u, np.empty(0, dtype=np.int32)
        return empty_u, [np.empty(int(n), dtype=np.int32) for n in lengths]

    if len(bases) == 0 or not bases.chunks:
        return _empty()

    src = bases
    if not pa.types.is_large_string(src.type) and src.nbytes >= 2**31 - 1:
        # Prevent 32-bit offset overflow inside the unified dictionary array.
        src = pa.chunked_array(
            [c.cast(pa.large_string()) for c in src.chunks], type=pa.large_string()
        )
    enc = pc.dictionary_encode(src)
    del src
    if enc.num_chunks == 0:
        return _empty()

    d_raw = enc.chunk(0).dictionary
    if len(d_raw) > 0x7FFF_FFFF:
        raise SystemExit(
            f"library has {len(d_raw)} unique sequences, exceeding int32 index range"
        )
    d = d_raw if pa.types.is_large_string(d_raw.type) else d_raw.cast(pa.large_string())
    del d_raw

    mask, any_dropped = _standard_base_mask(d)
    if any_dropped:
        uniq = d.filter(mask)
        mask_np = mask.to_numpy(zero_copy_only=False)  # guaranteed null-free
        lut = np.full(len(d), -1, dtype=np.int32)
        lut[mask_np] = np.arange(len(uniq), dtype=np.int32)
        del mask, mask_np, d
    else:
        uniq = d
        lut = None
        del d

    targets = (
        [np.empty(len(bases), dtype=np.int32)]
        if lengths is None
        else [np.empty(int(n), dtype=np.int32) for n in lengths]
    )
    t_idx = 0
    t_off = 0
    while t_idx < len(targets) and len(targets[t_idx]) == 0:
        t_idx += 1

    for ch in enc.chunks:
        idx_arr = ch.indices
        if idx_arr.null_count:
            vals = pc.fill_null(idx_arr, pa.scalar(-1, idx_arr.type)).to_numpy(
                zero_copy_only=False
            ).astype(np.int32, copy=False)
        else:
            vals = idx_arr.to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
        if lut is not None:
            if idx_arr.null_count:
                mapped = np.full(len(vals), -1, dtype=np.int32)
                valid = vals >= 0
                mapped[valid] = lut[vals[valid]]
                vals = mapped
            else:
                vals = lut[vals]
        c_off = 0
        c_len = len(vals)
        while c_off < c_len:
            dst = targets[t_idx]
            take = min(c_len - c_off, len(dst) - t_off)
            dst[t_off:t_off + take] = vals[c_off:c_off + take]
            c_off += take
            t_off += take
            if t_off == len(dst):
                t_idx += 1
                t_off = 0
                while t_idx < len(targets) and len(targets[t_idx]) == 0:
                    t_idx += 1
        del vals

    del enc, lut
    return (uniq, targets[0]) if lengths is None else (uniq, targets)
