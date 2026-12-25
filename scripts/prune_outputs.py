"""Prune a finished MuMDIA output directory to a retention tier.

  python prune_outputs.py <out_dir> --tier results|evidence|viewer|all [--apply] [--converted-mzml]
                          [--jobs N] [--run-cwd DIR] [--json]

Without ``--apply`` nothing is deleted: the script lists what the tier would remove and prints
the size of every tier. With ``--apply`` it deletes those files and appends a record to
``<out_dir>/pruned.json`` (each removed path, its size and the content hash the manifest
recorded for it, plus the SHA-256 of the manifest itself), so the provenance of the directory
stays complete.

The four tiers (docs/01_overview_and_dataflow.md, "Output retention"):

* ``all``: everything the engine writes (``--retain all``; the engine's own default is
  ``evidence``). Pruning to it removes nothing.
* ``viewer``: ``results`` plus the per-run evidence tables a viewer or a re-run of ``quant``,
  ``localise --experiment-dir`` and ``mumdia mobilogram`` read, and the converted spectra
  (``<run>/spectra/``). When the experiment's manifest has a non-null
  ``experiment.second_pass``, the evidence tables are the second pass's
  (``second_pass/<run>/``) and the first pass's per-run tables are removed; without a second
  pass (a single run, or an experiment where it did not apply) the first-pass tables ARE the
  evidence and are kept.
* ``evidence``: ``viewer`` with the converted peak tables, by far its largest part, reduced.
  ``<run>/spectra/spectra_ms1.parquet`` is removed. ``spectra_ms2.parquet`` is thinned in
  place: every row and every scalar column stays, and the peak lists (``mz``, ``intensity``,
  ``im``) are emptied for every scan whose ``rt_seconds`` is not, bit for bit, the ``apex_rt``
  of a row of the run's final scored table (``<run>/scored.parquet``, or ``psms_scored.parquet``
  of a single run) at ``run_psm_q`` of 5% or better, targets and decoys. The thinned table carries ``mumdia.thinned = apex_scans`` in its parquet
  footer, and a table that already carries it is left alone. A viewer still draws
  chromatograms and scores, the spectrum of each identification's apex scan, and an empty
  spectrum for every other scan. A ``quant`` re-run of a scanning-quadrupole run still works
  (it reads scalar columns). What reads other scans (``localise --experiment-dir``, a
  standalone search stage) refuses the thinned table and needs ``mumdia convert`` on the
  input first, which writes the full tables again. Thinning needs pyarrow; no other tier
  does. A run without a scored table that has ``apex_rt`` and a q column has its MS2 table removed
  instead.
  The dry run lists the tables it would thin with their current size; the size after
  thinning is not known without reading them.
* ``results``: the manifest, the configuration, the scored tables, the quantities, the LFQ
  matrices, the TSV reports, the second pass's empirical library and every ``.json`` sidecar
  (``cal.json``, ``*.masscal.json`` and the ``.report.json`` / ``.schema.json`` /
  ``.summary.json`` of every table, removed ones included). ``mumdia report --experiment-dir``
  runs on it.

The rules are the engine's own (``output.retain``, ``mumdia::retain``): a file is removed only
when it belongs to a class the tier drops. A file the rules do not know is kept and listed, so
a user's own files in the directory are never deleted; a file the manifest records as an input
of the run is kept as well, whatever its name. The script refuses a directory without
a manifest (``experiment_manifest.json`` or ``manifest.json``): the engine writes it last, so
its absence means the run did not finish.

``--converted-mzml`` also deletes the mzML the engine converted from a vendor input
(``raw::ensure_mzml`` writes it beside the input, outside the output directory). It is
removed only when the manifest records it as the input of a run whose command line named a
vendor file with the same stem, so an mzML the user supplied is never touched. Relative input
paths in the manifest are relative to the directory the run was started in; it is inferred
from ``--out-dir`` on the recorded command line, or given with ``--run-cwd``.

Hard links (``psms_competed.parquet`` is a hard link to ``features.parquet``) are counted once:
``bytes_freed`` adds a file's size only when every link to it inside the directory is removed.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

TIERS = ("results", "evidence", "viewer", "all")

# The class of a file decides which tiers keep it.
RESULTS = "results"  # every tier
VIEWER = "viewer"  # evidence, viewer and all: the evidence tables
SPECTRA = "spectra"  # viewer and all: the converted peak tables (evidence thins the MS2 one)
INTERMEDIATE = "intermediate"  # all only
SCRATCH = "scratch"  # all only (sidecar handoff files left by a killed worker)
UNKNOWN = "unknown"  # never removed

KEEPS = {
    "all": {RESULTS, VIEWER, SPECTRA, INTERMEDIATE, SCRATCH, UNKNOWN},
    "viewer": {RESULTS, VIEWER, SPECTRA, UNKNOWN},
    "evidence": {RESULTS, VIEWER, UNKNOWN},
    "results": {RESULTS, UNKNOWN},
}

MANIFESTS = ("experiment_manifest.json", "manifest.json")

# Files at the experiment root (or a single run's root) that are results.
ROOT_RESULTS = {
    "scored_combined.parquet",
    "scored_mbr.parquet",
    "mbr_transferred.parquet",
    "lfq_maxlfq.parquet",
    "lfq_maxlfq.parquet.peptide.parquet",
    "lfq_maxlfq.parquet.precursor.parquet",
    "quant_normalisation.parquet",
    "localisation_experiment.parquet",
    # The report's protein annotations, read by `mumdia report`.
    "protein_annotations.parquet",
}
# A FASTA-built library written into the output directory: the searched library, which a
# viewer shows predicted fragments from. Under a second pass the empirical library replaces it.
ROOT_LIBRARY = {
    "fragment_library_precursors.parquet",
    "fragment_library_fragments.parquet",
}
# Built on the way to a library or a calibration; read by nothing after the run.
ROOT_INTERMEDIATE = {
    "peptides.parquet",
    "peptidoforms.parquet",
    "fragment_library_precursors_deeplc.parquet",
}
# A run's results.
RUN_RESULTS = {
    "scored.parquet",
    "psms_scored.parquet",
    "peptide_quant.parquet",
    "protein_group_quant.parquet",
    "fragment_quant.parquet",
    "quant_fragments.parquet",
    "localisation.parquet",
}
# A run's evidence tables: what a viewer, `quant`, `localise` and `mobilogram` read. Under a
# second pass the second pass writes them again and these first-pass copies are not read.
RUN_EVIDENCE = {
    "run_windows.parquet",
    "chromatograms.parquet",
    # `extract.q1_traces`: the same traces on Q1 cycles (SCIEX ZT Scan DIA).
    "chromatograms_q1.parquet",
    "features.parquet",
    "psms_competed.parquet",
    "psms_extracted.parquet",
    "psms_extracted.parquet.peaks.parquet",
    "seed_psms.parquet",
}
# A run's working copies: libraries with recalibrated retention times, prefiltered
# libraries, the candidate audit and a PIN export.
# The peak tables of `<run>/spectra/`. The directory's other tables (the isolation windows
# and the MS2-to-MS1 map) are megabytes and stay with the evidence.
SPECTRA_PEAKS = {"spectra_ms1.parquet", "spectra_ms2.parquet"}
RUN_INTERMEDIATE = {
    "fragment_library_precursors_multihead.parquet",
    "fragment_library_precursors_ft.parquet",
    "fragment_library_precursors_deeplc.parquet",
    "library_tag_prefiltered_precursors.parquet",
    "library_tag_prefiltered_fragments.parquet",
    "peptidoforms_tag_prefiltered.parquet",
    "candidate_audit.parquet",
    "run.pin",
}
TMP = re.compile(r"\.tmp-\d+-\d+")
VENDOR_SUFFIXES = (".raw", ".d", ".wiff", ".wiff2")
# The parquet footer key and value of a thinned spectra_ms2.parquet (`mumdia::spectra`).
THINNED_KEY = "mumdia.thinned"
THINNED_APEX_SCANS = "apex_scans"
# Largest run_psm_q of a scored row whose apex scan keeps its peaks: the engine's
# `retain::THIN_Q_MAX`.
THIN_Q_MAX = 0.05


def _q_column(names) -> str | None:
    """The q column the cut reads: `run_psm_q`, or `q_value` in a table without it."""
    return next((c for c in ("run_psm_q", "q_value") if c in names), None)
THIN_LISTS = ("mz", "intensity", "im")


def _pyarrow():
    """pyarrow, imported only where a table is thinned: the other tiers run without it."""
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit(
            "--tier evidence thins spectra_ms2.parquet and needs pyarrow (pip install pyarrow); "
            "the other tiers do not"
        )
    return pa, pc, pq


def thin_state(table: Path, scored: Path) -> str:
    """What `evidence` does with the MS2 peak table `table`: ``thinned`` (it carries the
    marker and is left alone), ``thin`` (the run's scored table has ``apex_rt`` and a q
    column) or ``remove``."""
    _, _, pq = _pyarrow()
    if THINNED_KEY.encode() in (pq.read_metadata(table).metadata or {}):
        return "thinned"
    if scored.is_file():
        names = pq.read_schema(scored).names
        if "apex_rt" in names and _q_column(names):
            return "thin"
    return "remove"


def thin_ms2(table: Path, scored: Path, *, tmp_idx: int = 0) -> dict:
    """Thin the MS2 peak table `table` in place to the apex scans of `scored`.

    Every row and every scalar column is kept, in order. The peak lists of a row are kept when
    its ``rt_seconds`` has the bit pattern of the ``apex_rt`` of a row of `scored` at
    ``run_psm_q <= THIN_Q_MAX`` and replaced by an empty list otherwise. One row group is in memory at a time; the result is written beside
    the table and renamed over it, with `THINNED_KEY` in the footer. The engine's
    `mumdia::spectra::thin_ms2` writes a table of equal content.
    """
    pa, pc, pq = _pyarrow()

    def bits(col):  # float64 as its bit pattern, so equality is bit for bit
        return pa.chunked_array([c.view(pa.int64()) for c in col.chunks], type=pa.int64())

    def n_peaks(col):
        return pc.sum(pc.list_value_length(col)).as_py() or 0

    try:
        q = _q_column(pq.read_schema(scored).names)
        rows = pq.read_table(scored, columns=["apex_rt", q])
        rows = rows.filter(pc.less_equal(rows.column(q), THIN_Q_MAX))
        apex = bits(rows.column("apex_rt").drop_null()).unique()
        del rows
        st = {"scans": 0, "scans_kept": 0, "peaks_before": 0, "peaks_after": 0}
        tmp = table.with_name(table.name + f".tmp-{os.getpid()}-{tmp_idx}")
        try:
            # Both closed before the rename: Windows does not replace an open file.
            with pq.ParquetFile(table) as pf:
                schema = pf.schema_arrow
                schema = schema.with_metadata(
                    {**(schema.metadata or {}), THINNED_KEY.encode(): THINNED_APEX_SCANS.encode()})
                with pq.ParquetWriter(tmp, schema) as w:
                    for g in range(pf.num_row_groups):
                        t = pf.read_row_group(g)
                        if t.num_rows == 0:
                            del t
                            continue
                        keep = pc.is_in(bits(t.column("rt_seconds")), value_set=apex)
                        st["scans"] += t.num_rows
                        st["scans_kept"] += pc.sum(keep).as_py() or 0
                        st["peaks_before"] += n_peaks(t.column("mz"))
                        for name in (n for n in THIN_LISTS if n in schema.names):
                            col = t.column(name)
                            t = t.set_column(
                                t.schema.get_field_index(name), schema.field(name),
                                pc.if_else(keep, col, pa.scalar([], type=col.type)))
                        st["peaks_after"] += n_peaks(t.column("mz"))
                        # One row group per source row group, as the engine's thinning writes.
                        w.write_table(
                            t.replace_schema_metadata(schema.metadata), row_group_size=t.num_rows)
                        del t, keep
            os.replace(tmp, table)
        finally:
            if tmp.exists():
                tmp.unlink()
        del apex
        # The table's report keeps the full table's hash and gains what was done to it.
        rep = table.with_name(table.name + ".report.json")
        if rep.is_file():
            with open(rep, encoding="utf-8") as fh:
                j = json.load(fh)
            j.setdefault("stats", {}).update(
                {"thinned": THINNED_APEX_SCANS, **{f"thinned_{k}": v for k, v in st.items()}})
            rtmp = rep.with_name(rep.name + f".tmp-{os.getpid()}-{tmp_idx}")
            try:
                with open(rtmp, "w", encoding="utf-8") as fh:
                    json.dump(j, fh, indent=2)
                os.replace(rtmp, rep)
            finally:
                if rtmp.exists():
                    rtmp.unlink()
        return st
    finally:
        pa.default_memory_pool().release_unused()


def classify(rel: str, layout: dict) -> str:
    """The class of the file at ``rel`` (POSIX, relative to the output directory).

    ``layout`` has ``experiment`` (bool), ``runs`` (the run directory names),
    ``second_pass`` (bool: the manifest's ``experiment.second_pass`` is not null) and,
    optionally, ``inputs``: the run's own input files inside the directory, which are the
    user's and are never removed, whatever their name (the engine's ``retain::inputs_in``).
    """
    p = PurePosixPath(rel)
    parts = p.parts
    name = p.name
    if TMP.search(name) or rel in layout.get("inputs", ()):
        return UNKNOWN
    if "sidecar_work" in parts[:-1]:
        return SCRATCH
    if name.endswith(".json") or name.endswith(".tsv"):
        return RESULTS
    second = layout["second_pass"]
    if not layout["experiment"]:
        return _run_class(parts, second=False, root=True)
    top = parts[0]
    if len(parts) == 1:
        return _root_class(name, second)
    if top == "first_pass":
        # The first-pass rescore: superseded by the second pass's, or copied up to the
        # experiment root when the second pass did not apply.
        return INTERMEDIATE
    if top == "second_pass":
        if len(parts) >= 2 and parts[1] == "library":
            return RESULTS
        if len(parts) >= 3 and parts[1] in layout["runs"]:
            return VIEWER if second else UNKNOWN
        return UNKNOWN
    if top in layout["runs"]:
        return _run_class(parts[1:], second=second, root=False)
    return UNKNOWN


def _root_class(name: str, second: bool) -> str:
    if name in ROOT_RESULTS:
        return RESULTS
    if name in ROOT_LIBRARY:
        return INTERMEDIATE if second else VIEWER
    if name in ROOT_INTERMEDIATE:
        return INTERMEDIATE
    return UNKNOWN


def _run_class(parts: tuple, *, second: bool, root: bool) -> str:
    name = parts[-1]
    if len(parts) == 1:
        if root:
            c = _root_class(name, second)
            if c != UNKNOWN:
                return c
        if name in RUN_RESULTS:
            return RESULTS
        if name in RUN_EVIDENCE:
            return INTERMEDIATE if second else VIEWER
        if name in RUN_INTERMEDIATE:
            return INTERMEDIATE
        return UNKNOWN
    sub = parts[0]
    if sub == "spectra":
        return SPECTRA if name in SPECTRA_PEAKS else VIEWER
    if sub == "rt_bootstrap":
        return INTERMEDIATE
    if sub == "groups":
        # Window-group bands (docs/33): each band's evidence tables and the overlap losers.
        return INTERMEDIATE if second else VIEWER
    return UNKNOWN


def load_manifest(out: Path) -> tuple[Path, dict]:
    for n in MANIFESTS:
        m = out / n
        if m.is_file():
            with open(m, encoding="utf-8") as fh:
                return m, json.load(fh)
    raise SystemExit(
        f"{out}: no {' or '.join(MANIFESTS)}; the run did not finish (the engine writes the "
        "manifest last), so nothing is pruned"
    )


def layout_of(manifest_name: str, m: dict) -> dict:
    e = m.get("experiment")
    if manifest_name == "experiment_manifest.json" and isinstance(e, dict):
        runs = [str(r) for r in e.get("runs") or []]
        if not runs:
            raise SystemExit("experiment_manifest.json: experiment.runs is empty")
        return {
            "experiment": True,
            "runs": set(runs),
            "second_pass": e.get("second_pass") is not None,
        }
    return {"experiment": False, "runs": set(), "second_pass": False}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cli_value(args: list, flag: str) -> list:
    out = []
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            out.append(args[i + 1])
        elif a.startswith(flag + "="):
            out.append(a.split("=", 1)[1])
    return out


def run_cwd(out: Path, m: dict) -> Path | None:
    """The directory the run was started in, from ``--out-dir`` on its command line."""
    given = _cli_value(m.get("cli_args") or [], "--out-dir")
    if not given:
        return None
    g = Path(given[-1])
    if g.is_absolute():
        return None  # absolute paths need no base
    a = out.resolve()
    gp = [x for x in g.parts if x not in (".", "")]
    if len(gp) <= len(a.parts) and list(a.parts[len(a.parts) - len(gp):]) == gp:
        return Path(*a.parts[: len(a.parts) - len(gp)])
    return None


def artifact_hashes(out: Path, m: dict, base: Path | None) -> dict:
    """Relative path (POSIX) -> the manifest's content hash, for every recorded artifact."""
    res = {}
    o = out.resolve()
    for rec in (m.get("artifacts") or {}).values():
        if not isinstance(rec, dict) or "path" not in rec:
            continue
        p = Path(rec["path"])
        if not p.is_absolute() and base is not None:
            p = base / p
        try:
            rel = p.resolve().relative_to(o).as_posix()
        except ValueError:
            continue
        res[rel] = rec.get("content_hash")
    return res


def converted_mzml(m: dict, base: Path | None) -> list:
    """The mzML files the engine converted from a vendor input, as recorded inputs."""
    cli = _cli_value(m.get("cli_args") or [], "--mzml")
    vendor_stems = {}
    for c in cli:
        cp = Path(c)
        if cp.suffix.lower() in VENDOR_SUFFIXES:
            vendor_stems[(str(cp.parent), cp.stem)] = c
    found = []
    for key, rec in sorted((m.get("inputs") or {}).items()):
        if not key.startswith("mzml[") or not isinstance(rec, dict):
            continue
        p = Path(rec.get("path", ""))
        if p.suffix.lower() != ".mzml":
            continue
        if (str(p.parent), p.stem) not in vendor_stems:
            continue
        if not p.is_absolute():
            if base is None:
                continue
            p = base / p
        found.append({"input": key, "path": p, "content_hash": rec.get("content_hash")})
    return found


def walk(out: Path) -> list:
    files = []
    for dirpath, dirnames, filenames in os.walk(out):
        dirnames.sort()
        # A `.d` directory inside the output (not expected) is data, never walked into.
        dirnames[:] = [d for d in dirnames if not d.lower().endswith(".d")]
        for f in sorted(filenames):
            full = Path(dirpath) / f
            if full.is_symlink():
                continue
            files.append(full)
    return files


def plan(out: Path, tier: str, *, with_mzml: bool, cwd: Path | None = None) -> dict:
    if tier not in TIERS:
        raise SystemExit(f"--tier must be one of {', '.join(TIERS)}")
    mpath, m = load_manifest(out)
    layout = layout_of(mpath.name, m)
    base = cwd if cwd is not None else run_cwd(out, m)
    hashes = artifact_hashes(out, m, base)
    # The manifest's inputs that lie in the directory, by the same path rule as its artifacts.
    layout["inputs"] = set(artifact_hashes(out, {"artifacts": m.get("inputs")}, base))
    entries = []
    for f in walk(out):
        rel = f.relative_to(out).as_posix()
        if rel == "pruned.json":
            continue
        st = f.stat()
        entries.append(
            {
                "path": rel,
                "class": classify(rel, layout),
                "bytes": st.st_size,
                "inode": (st.st_dev, st.st_ino) if st.st_ino else None,
                "links": st.st_nlink,
            }
        )
    links_in_dir = {}
    for e in entries:
        if e["inode"] is not None:
            links_in_dir[e["inode"]] = links_in_dir.get(e["inode"], 0) + 1

    def unique_bytes(sel) -> int:
        seen, total = set(), 0
        for e in sel:
            if e["inode"] is not None:
                if e["inode"] in seen:
                    continue
                seen.add(e["inode"])
            total += e["bytes"]
        return total

    sizes = {t: unique_bytes(e for e in entries if e["class"] in KEEPS[t]) for t in TIERS}
    removed = [e for e in entries if e["class"] not in KEEPS[tier]]
    # `evidence` thins the MS2 peak tables rather than removing them. Their size is in no
    # tier's total above: what they shrink to is not known without reading them.
    ms2 = [e for e in entries
           if e["class"] == SPECTRA and PurePosixPath(e["path"]).name == "spectra_ms2.parquet"]
    thin, already = [], []
    if tier == "evidence":
        for e in ms2:
            scored = PurePosixPath(e["path"]).parent.parent / (
                "scored.parquet" if layout["experiment"] else "psms_scored.parquet")
            state = thin_state(out / e["path"], out / scored)
            if state == "remove":
                print(f"warning: {e['path']}: no {scored} with apex_rt and a q column, so the table "
                      "is removed rather than thinned", file=sys.stderr)
                continue
            removed.remove(e)
            if state == "thin":
                thin.append({**e, "scored": scored.as_posix()})
            else:
                already.append(e["path"])
    removed_inodes = {}
    for e in removed:
        if e["inode"] is not None:
            removed_inodes[e["inode"]] = removed_inodes.get(e["inode"], 0) + 1
    freed, seen = 0, set()
    for e in removed:
        ino = e["inode"]
        if ino is None:
            freed += e["bytes"]
        elif ino not in seen and removed_inodes[ino] == links_in_dir[ino] == e["links"]:
            seen.add(ino)
            freed += e["bytes"]
    mz = []
    if with_mzml and tier != "all":
        for c in converted_mzml(m, base):
            p = c["path"]
            if p.is_file():
                mz.append(
                    {
                        "path": str(p),
                        "input": c["input"],
                        "bytes": p.stat().st_size,
                        "content_hash": c["content_hash"],
                    }
                )
    return {
        "out_dir": str(out),
        "tier": tier,
        "manifest": {"path": mpath.name, "sha256": _sha256(mpath)},
        "experiment": layout["experiment"],
        "second_pass": layout["second_pass"],
        "tier_bytes": sizes,
        # Not in `tier_bytes["evidence"]`: the MS2 peak tables that tier keeps thinned, at
        # their current size.
        "evidence_spectra_ms2": {"tables": len(ms2), "bytes_now": sum(e["bytes"] for e in ms2)},
        "thinned": [
            {
                "path": e["path"],
                "scored": e["scored"],
                "bytes": e["bytes"],
                "content_hash": hashes.get(e["path"]),
            }
            for e in thin
        ],
        "already_thinned": already,
        "removed": [
            {
                "path": e["path"],
                "class": e["class"],
                "bytes": e["bytes"],
                "content_hash": hashes.get(e["path"]),
            }
            for e in removed
        ],
        "bytes_removed": sum(e["bytes"] for e in removed),
        "bytes_freed": freed,
        "unclassified_kept": [e["path"] for e in entries if e["class"] == UNKNOWN],
        "converted_mzml": mz,
    }


def apply(out: Path, p: dict, *, jobs: int | None = None) -> None:
    workers = min(4, os.cpu_count() or 1) if jobs is None else int(jobs)
    if workers < 1:
        raise ValueError("jobs must be >= 1")
    removed, mzml, thinned = [], [], []
    try:
        # Thinned first: a table that cannot be thinned stops the prune before anything goes.
        tasks = p["thinned"]
        if tasks:
            _pyarrow()

            def _run_one(idx: int, e: dict) -> dict:
                st = thin_ms2(out / e["path"], out / e["scored"], tmp_idx=idx)
                return {
                    "path": e["path"],
                    "bytes_before": e["bytes"],
                    "bytes_after": (out / e["path"]).stat().st_size,
                    "scans": st["scans"],
                    "scans_kept": st["scans_kept"],
                    "content_hash": e["content_hash"],
                }

            if len(tasks) <= 1 or workers <= 1:
                for idx, e in enumerate(tasks):
                    thinned.append(_run_one(idx, e))
            else:
                done_by_idx: dict[int, dict] = {}
                first_exc: BaseException | None = None
                try:
                    with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
                        futs = {pool.submit(_run_one, idx, e): idx for idx, e in enumerate(tasks)}
                        for fut in as_completed(futs):
                            idx = futs[fut]
                            try:
                                done_by_idx[idx] = fut.result()
                            except BaseException as exc:
                                if first_exc is None:
                                    first_exc = exc
                                    for other in futs:
                                        other.cancel()
                finally:
                    thinned = [done_by_idx[idx] for idx in sorted(done_by_idx)]
                if first_exc is not None:
                    raise first_exc
        for e in p["removed"]:
            (out / e["path"]).unlink()
            removed.append(e)
        for e in p["converted_mzml"]:
            Path(e["path"]).unlink()
            mzml.append(e)
    finally:
        # Recorded even when a removal fails halfway (a file held open on Windows), so no file
        # the manifest lists disappears without a record. The byte totals stay the plan's,
        # plus what thinning released.
        freed = sum(max(e["bytes_before"] - e["bytes_after"], 0) for e in thinned)
        _record(out, {**p, "removed": removed, "converted_mzml": mzml, "thinned": thinned,
                      "bytes_freed": p["bytes_freed"] + freed})
    # Directories the prune emptied (never the output directory itself, nor a directory
    # that was empty before).
    emptied = set()
    for e in p["removed"]:
        d = (out / e["path"]).parent
        while d != out and out in d.parents:
            emptied.add(d)
            d = d.parent
    for d in sorted(emptied, key=lambda x: -len(x.parts)):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()


def _record(out: Path, p: dict) -> None:
    """Append the prune `p` to `<out>/pruned.json`."""
    rec_path = out / "pruned.json"
    history = []
    if rec_path.is_file():
        with open(rec_path, encoding="utf-8") as fh:
            history = json.load(fh).get("prunes", [])
    # The thinning keys are recorded only when a table was thinned or left thinned.
    entry = {k: v for k, v in p.items()
             if k not in ("out_dir", "unclassified_kept", "evidence_spectra_ms2")
             and not (k in ("thinned", "already_thinned") and not v)}
    entry["tool"] = "scripts/prune_outputs.py"
    entry["date"] = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    history.append(entry)
    tmp = rec_path.with_name(rec_path.name + f".tmp-{os.getpid()}-0")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"prunes": history}, fh, indent=1)
        fh.write("\n")
    os.replace(tmp, rec_path)


def _gb(n: int) -> str:
    return f"{n / 1e9:.2f} GB"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out_dir")
    ap.add_argument("--tier", required=True, choices=TIERS)
    ap.add_argument("--apply", action="store_true", help="delete (default: dry run)")
    ap.add_argument(
        "--converted-mzml",
        action="store_true",
        help="also delete the mzML converted from each vendor input (outside out_dir)",
    )
    ap.add_argument(
        "--jobs",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="concurrent spectra_ms2.parquet thinning jobs for --tier evidence (default: min(4, cpu_count))",
    )
    ap.add_argument("--run-cwd", help="the directory the run was started in")
    ap.add_argument("--json", action="store_true", help="print the plan as JSON")
    a = ap.parse_args(argv)
    if a.jobs < 1:
        raise SystemExit("--jobs must be >= 1")
    out = Path(a.out_dir)
    if not out.is_dir():
        raise SystemExit(f"{out}: not a directory")
    p = plan(
        out,
        a.tier,
        with_mzml=a.converted_mzml,
        cwd=Path(a.run_cwd).resolve() if a.run_cwd else None,
    )
    if a.converted_mzml and not p["converted_mzml"] and a.tier != "all":
        print("note: no converted mzML found (none recorded, or the run directory is unknown: "
              "pass --run-cwd)", file=sys.stderr)
    if a.json:
        json.dump(p, sys.stdout, indent=1)
        print()
    else:
        kind = "experiment" if p["experiment"] else "single run"
        sp = "second pass applied" if p["second_pass"] else "no second pass"
        print(f"{out}: {kind}, {sp}")
        ms2 = p["evidence_spectra_ms2"]
        for t in TIERS:
            print(f"  tier {t:8s} keeps {_gb(p['tier_bytes'][t])}" + (
                f", plus {ms2['tables']} spectra_ms2.parquet thinned to their apex scans "
                f"({_gb(ms2['bytes_now'])} as they are now; the size after thinning is not "
                "known without reading them)"
                if t == "evidence" and ms2["tables"] else ""))
        print(
            f"tier {a.tier}: removes {len(p['removed'])} files, {_gb(p['bytes_freed'])} freed"
            + (
                f", and thins {len(p['thinned'])} spectra_ms2.parquet "
                f"({_gb(sum(e['bytes'] for e in p['thinned']))} now; what thinning frees is "
                "not known before it is applied)"
                if p["thinned"]
                else ""
            )
            + (
                f", plus {len(p['converted_mzml'])} converted mzML "
                f"({_gb(sum(e['bytes'] for e in p['converted_mzml']))})"
                if p["converted_mzml"]
                else ""
            )
        )
        for e in p["thinned"]:
            print(f"  ~ {e['path']}  (thinned to the apex scans of {e['scored']}, "
                  f"{e['bytes']} B now)")
        for r in p["already_thinned"]:
            print(f"  = {r}  (already thinned, left alone)")
        for e in p["removed"]:
            print(f"  - {e['path']}  ({e['class']}, {e['bytes']} B)")
        for e in p["converted_mzml"]:
            print(f"  - {e['path']}  (converted mzML, {e['bytes']} B)")
        if p["unclassified_kept"]:
            print(f"kept, not known to the rules ({len(p['unclassified_kept'])}):")
            for r in p["unclassified_kept"]:
                print(f"  ? {r}")
    if a.apply:
        apply(out, p, jobs=a.jobs)
        print(f"pruned; recorded in {out / 'pruned.json'}")
    elif p["thinned"]:
        print("dry run: nothing deleted or thinned; pass --apply to do both")
    elif p["removed"] or p["converted_mzml"]:
        print("dry run: nothing deleted; pass --apply to delete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
