"""Merge an empirical spectral library into a predicted spectral library (#320 / hybrid v2).

An empirical library (MS2 fragmentation spectra observed in earlier DDA, GPF-DIA, or DIA
runs) covers peptides already measured on the instrument; a predicted library covers the
full proteome digest (whether built with ``mumdia predict-frag`` using AlphaPeptDeep/MS2PIP
or imported from DIA-NN/Prosit/Koina). This tool replaces the predicted fragment spectra of
shared precursors with empirical MS2 spectra while keeping predicted RT placeholders
(discarding empirical RTs, since gradient/LC alignment cannot be guaranteed) and reusing the
predicted library's existing paired reverse decoys without re-predicting the whole library.

Retention time and ion mobility:
- Empirical retention times are discarded. Every shared entry keeps the predicted library's
  ``predicted_irt`` (and empirical-only entries receive a finite median placeholder), so
  downstream searches MUST use DeepLC RT prediction/calibration
  (``rt_im_train.library_irt = "auto"`` with DeepLC configured, or ``"deeplc"``).
- On 4D diaPASEF libraries carrying ``predicted_im``, shared targets and their paired decoys
  keep the predicted ``predicted_im`` symmetrically (never copying raw empirical 1/K0 onto
  targets alone); empirical-only entries receive nullable null (NaN).

Decoy handling:
- Predicted-only entries keep their existing fragments untouched (streamed by row group).
- Shared entries replaced by empirical MS2 reuse their paired decoy from the predicted
  library (supporting both imported libraries paired on ``(peptidoform_id, charge)`` and
  FASTA-built libraries paired on ``(base_peptide_id, charge, mod_composition)``). Under
  ``--decoy-fragments match`` (default), each Tier-0 decoy is trimmed to match its target's
  ``(n_fragments, frag_charge 1/2)`` counts by highest intensity, then max-normalized.
- Empirical-only entries default to ``--empirical-only drop``. Passing ``--empirical-only keep``
  on a target+decoy library requires ``--decoy-predictor diann|peptdeep|ms2pip`` so only
  the added empirical-only entries (and any colliding pre-existing decoys) have reverse
  decoys built and predicted while maintaining the strict no-target-overlap invariant.

FDR warning:
- Mixing empirical MS2 spectra and predicted decoy spectra can make reported target-decoy
  q-values optimistic because empirical libraries carry selection-biased identifications
  (on the E. coli + human entrapment benchmark, a sibling-DIA merge reported +5.2% precursors
  at nominal q = 1% at a measured entrapment FDP of 1.43%, and -0.8% at a true 1% FDP;
  ``docs/13_sidecars.md``). Prefer stricter empirical admission (``--max-emp-q 0.001``),
  orthogonal DDA/GPF-DIA libraries over sibling DIA, and entrapment validation.

Usage:
  python merge_libraries.py
      (--empirical-diann <lib.parquet|lib.tsv> |
       --empirical-precursors <emp_prec.parquet> --empirical-fragments <emp_frag.parquet>)
      --predicted-precursors <pred_prec.parquet> --predicted-fragments <pred_frag.parquet>
      --out-precursors <out_prec.parquet> --out-fragments <out_frag.parquet>
      [--min-emp-fragments 6] [--max-emp-fragments 0]
      [--fragment-mz-min 0] [--fragment-mz-max 0]
      [--emp-report <report.parquet|report.tsv> --max-emp-q 0.01 [--emp-q-col COL]]
      [--min-pred-cosine 0.0]
      [--empirical-only drop|keep] [--decoy-predictor none|diann|peptdeep|ms2pip]
      [--decoy-fragments match|all]
      [--fasta <proteins.fasta> [--remap-enzyme trypsin_p] [--remap-unmapped drop|keep]]
      [--work-dir <dir>] [--summary <out.json>]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import import_diann_lib  # noqa: E402
import make_reverse_decoys as mrd  # noqa: E402
import predict_decoys  # noqa: E402
from _lib_io import (  # noqa: E402
    ANNOTATION_COLUMNS,
    FRAGMENT_SCHEMA,
    MZ_BIN_MAX,
    embed_annotations,
    has_annotation_columns,
    il_key,
    mz_bins,
    narrow_table,
    read_parquet_df,
    read_parquet_table,
    retire_side_table,
    sort_fragments_by_candidate,
    strip_decoy,
    stripped,
    write_engine_parquet,
)

# Required columns of any MuMDIA precursor table.
_REQ_PREC = (
    "candidate_id",
    "peptidoform",
    "charge",
    "precursor_mz",
    "predicted_irt",
    "label",
    "protein",
)
_REQ_FRAG = (
    "candidate_id",
    "mz",
    "predicted_intensity",
    "name",
    "ion_type",
    "ordinal",
    "frag_charge",
)

# Column aliases accepted when converting DIA-NN / OpenSWATH TSV libraries into
# DIA-NN parquet column names before calling import_diann_lib.py.
_TSV_COL_ALIASES = {
    "ModifiedPeptideSequence": "Modified.Sequence",
    "ModifiedPeptide": "Modified.Sequence",
    "StrippedPeptideSequence": "Stripped.Sequence",
    "PeptideSequence": "Stripped.Sequence",
    "StrippedPeptide": "Stripped.Sequence",
    "PrecursorCharge": "Precursor.Charge",
    "PrecursorMz": "Precursor.Mz",
    "NormalizedRetentionTime": "RT",
    "iRT": "RT",
    "Tr_recalibrated": "RT",
    "ProductMz": "Product.Mz",
    "LibraryIntensity": "Relative.Intensity",
    "RelativeIntensity": "Relative.Intensity",
    "FragmentType": "Fragment.Type",
    "FragmentNumber": "Fragment.Series.Number",
    "FragmentSeriesNumber": "Fragment.Series.Number",
    "FragmentCharge": "Fragment.Charge",
    "FragmentLossType": "Fragment.Loss.Type",
    "IonMobility": "IM",
    "ProteinName": "Protein.Names",
    "Protein.Name": "Protein.Names",
    "ProteinId": "Protein.Ids",
    "Protein.Group": "Protein.Ids",
    "GeneName": "Genes",
}

_UNIMOD_BRACKET_RE = re.compile(r"\[UniMod:(\d+)\]")
_CTERM_RE = re.compile(r"-\[([^\]]*)\]$")
_PAIR_MZ_TOL = 1e-3

FDR_WARNING = (
    "WARNING (FDR): This hybrid library replaces predicted MS2 spectra with empirical MS2 spectra "
    "while scoring against predicted decoys. Empirical libraries carry selection-biased "
    "identifications from prior searches, so reported target-decoy q-values may be optimistic "
    "(e.g. 1.43% measured entrapment FDP at nominal q = 1% and -0.8% at true 1% FDP on sibling-DIA "
    "E. coli + human; docs/13_sidecars.md). Prefer stricter empirical cuts (--max-emp-q 0.001), "
    "orthogonal DDA/GPF-DIA libraries, and entrapment validation when reporting strict FDR."
)

RT_WARNING = (
    "WARNING (RT): Empirical retention times were discarded because LC alignment across acquisitions "
    "cannot be guaranteed; search this hybrid library with rt_im_train.library_irt = \"auto\" (with "
    "DeepLC configured) or \"deeplc\", NOT \"library\"."
)


def _is_parquet_file(path: str) -> bool:
    """Detect Parquet files by magic bytes or file extension."""
    if str(path).lower().endswith((".parquet", ".pq")):
        return True
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == b"PAR1"
    except OSError:
        return False


def _normalize_diann_modseq(seq: str) -> str:
    """Convert `[UniMod:N]` and surrounding `_` markers to DIA-NN parquet notation."""
    s = str(seq).strip()
    if len(s) >= 2 and s.startswith("_") and s.endswith("_"):
        s = s[1:-1]
    return _UNIMOD_BRACKET_RE.sub(r"(UniMod:\1)", s)


def _run_cmd(cmd: list[str], log=print) -> None:
    log("$ " + " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True)


def import_diann_empirical(
    diann_path: str, work_dir: str, keep_unimod: str | None = None, log=print
) -> tuple[str, str]:
    """Import a DIA-NN fragment-level `.parquet` or `.tsv`/`.txt` library via `import_diann_lib.py`."""
    if not os.path.isfile(diann_path):
        raise SystemExit(f"--empirical-diann {diann_path}: no such file")
    os.makedirs(work_dir, exist_ok=True)

    inp_parquet = diann_path
    if not _is_parquet_file(diann_path):
        # Convert TSV/OpenSWATH table chunk-by-chunk into a canonical DIA-NN staging parquet.
        stage_pq = os.path.join(work_dir, "empirical_diann_tsv.parquet")
        writer = None
        schema = None
        try:
            for chunk in pd.read_csv(diann_path, sep="\t", chunksize=250_000, low_memory=False):
                ren = {c: _TSV_COL_ALIASES[c] for c in chunk.columns if c in _TSV_COL_ALIASES}
                if ren:
                    # Keep the canonical column if both canonical and alias were already present.
                    drop_dups = [c for c, dst in ren.items() if dst in chunk.columns and c != dst]
                    if drop_dups:
                        chunk = chunk.drop(columns=drop_dups)
                    chunk = chunk.rename(columns={c: dst for c, dst in ren.items() if c not in drop_dups})
                if "Modified.Sequence" in chunk.columns:
                    chunk["Modified.Sequence"] = chunk["Modified.Sequence"].map(_normalize_diann_modseq)
                tbl = narrow_table(pa.Table.from_pandas(chunk, preserve_index=False))
                if schema is None:
                    schema = tbl.schema
                    writer = pq.ParquetWriter(stage_pq, schema, compression="snappy")
                else:
                    tbl = tbl.cast(schema)
                writer.write_table(tbl)
        finally:
            if writer is not None:
                writer.close()
        if schema is None:
            raise SystemExit(f"--empirical-diann {diann_path}: empty library file")
        inp_parquet = stage_pq

    emp_prec = os.path.join(work_dir, "emp_imported_precursors.parquet")
    emp_frag = os.path.join(work_dir, "emp_imported_fragments.parquet")
    cmd = [sys.executable, os.path.join(HERE, "import_diann_lib.py"), inp_parquet, emp_prec, emp_frag]
    if keep_unimod:
        cmd += ["--keep-unimod", keep_unimod]
    _run_cmd(cmd, log=log)
    return emp_prec, emp_frag


def load_emp_report_keys(
    report_path: str, max_q: float, q_col: str | None = None, log=print
) -> set[tuple[str, int]]:
    """Return `(peptidoform, charge)` keys whose minimum report q-value <= `max_q`."""
    if not os.path.isfile(report_path):
        raise SystemExit(f"--emp-report {report_path}: no such file")
    q_candidates = (q_col,) if q_col else ("Global.Q.Value", "Lib.Q.Value", "Q.Value")

    def resolve_cols(cols):
        seq_c = next((c for c in ("Modified.Sequence", "ModifiedPeptideSequence", "ModifiedPeptide") if c in cols), None)
        chg_c = next((c for c in ("Precursor.Charge", "PrecursorCharge", "Charge") if c in cols), None)
        qv_c = next((c for c in q_candidates if c in cols), None)
        if not seq_c or not chg_c or not qv_c:
            raise SystemExit(
                f"--emp-report {report_path}: could not locate sequence ({seq_c}), charge ({chg_c}), "
                f"and q-value ({qv_c} among {q_candidates}) columns"
            )
        return seq_c, chg_c, qv_c

    min_q: dict[tuple[str, int], float] = {}
    pform_cache: dict[str, str] = {}

    def ingest_df(df, seq_c, chg_c, qv_c):
        qvals = pd.to_numeric(df[qv_c], errors="coerce").to_numpy()
        valid = np.isfinite(qvals) & (qvals <= max_q)
        if not valid.any():
            return
        seqs = df.loc[valid, seq_c].astype(str).to_numpy()
        chgs = df.loc[valid, chg_c].astype(np.int64).to_numpy()
        qs = qvals[valid]
        for raw_s, z, q in zip(seqs, chgs, qs):
            pf = pform_cache.get(raw_s)
            if pf is None:
                norm = _normalize_diann_modseq(raw_s)
                pf = import_diann_lib.to_proforma(norm)
                pform_cache[raw_s] = pf
            k = (pf, int(z))
            prev = min_q.get(k)
            if prev is None or q < prev:
                min_q[k] = float(q)

    if _is_parquet_file(report_path):
        pf = pq.ParquetFile(report_path, pre_buffer=False)
        try:
            seq_c, chg_c, qv_c = resolve_cols(set(pf.schema_arrow.names))
            for rg in range(pf.num_row_groups):
                df = pf.read_row_group(
                    rg, columns=[seq_c, chg_c, qv_c], use_threads=False
                ).to_pandas(use_threads=False)
                ingest_df(df, seq_c, chg_c, qv_c)
        finally:
            pf.close()
    else:
        hdr = pd.read_csv(report_path, sep="\t", nrows=0)
        seq_c, chg_c, qv_c = resolve_cols(set(hdr.columns))
        for chunk in pd.read_csv(report_path, sep="\t", usecols=[seq_c, chg_c, qv_c], chunksize=250_000):
            ingest_df(chunk, seq_c, chg_c, qv_c)

    keys = {k for k, q in min_q.items() if q <= max_q}
    log(f"emp-report: {len(keys)} distinct (peptidoform, charge) entries pass {q_candidates} <= {max_q}")
    return keys


def mod_composition(peptidoform: str) -> tuple[int, ...]:
    """Sorted modification mass deltas in 1e-4 Da (matching `localise::hypotheses::composition_key`)."""
    s = strip_decoy(str(peptidoform))
    ct = _CTERM_RE.search(s)
    deltas = []
    if ct:
        deltas.append(round(mrd.mod_mass(ct.group(1)) * 1e4))
        s = s[:ct.start()]
    nt, rest = mrd.split_nterm(s)
    if nt:
        deltas.append(round(mrd.mod_mass(nt) * 1e4))
    for _, mod in mrd.TOK.findall(rest):
        if mod:
            deltas.append(round(mrd.mod_mass(mod[1:-1]) * 1e4))
    deltas.sort()
    return tuple(deltas)


def load_precursor_table(path: str, what: str) -> pd.DataFrame:
    """Load a MuMDIA precursor parquet table with embedded protein annotations."""
    df = read_parquet_df(path)
    missing = [c for c in _REQ_PREC if c not in df.columns]
    if missing:
        raise SystemExit(f"{what} library {path}: missing precursor column(s) {missing}")
    cid = df["candidate_id"].to_numpy(dtype=np.int64)
    if not np.array_equal(cid, np.arange(len(df), dtype=np.int64)):
        raise SystemExit(f"{what} library {path}: candidate_id must be contiguous 0..{len(df) - 1}")
    df, _ = embed_annotations(df, path)
    return df


def pair_predicted_library(
    pred_prec: pd.DataFrame, log=print
) -> tuple[pd.DataFrame, dict[int, int], bool]:
    """Pair targets and decoys in ANY MuMDIA predicted library.

    Supports:
    - Target-only predicted libraries (no decoys).
    - Imported DIA-NN libraries where targets and decoys share `(peptidoform_id, charge)`.
    - FASTA-built libraries (`mumdia predict-frag`) where decoys have distinct `peptidoform_id`s
      and pair via `(base_peptide_id, charge, mod_composition)` with matching `precursor_mz`.

    Returns `(targets_df, target_old_cid -> decoy_old_cid, has_decoys)`.
    """
    labels = pred_prec["label"].astype(str)
    targets = pred_prec[labels == "target"].copy().reset_index(drop=True)
    decoys = pred_prec[labels == "decoy"].copy().reset_index(drop=True)
    if targets.empty:
        raise SystemExit("predicted library has no target precursors")
    dup = targets.duplicated(["peptidoform", "charge"])
    if dup.any():
        raise SystemExit(
            f"predicted library has {int(dup.sum())} duplicate target (peptidoform, charge) key(s)"
        )
    if decoys.empty:
        log(f"predicted library: {len(targets)} targets, target-only (no decoys)")
        return targets, {}, False

    pair_map: dict[int, int] = {}
    has_pfid = "peptidoform_id" in pred_prec.columns

    # Strategy 1: direct `(peptidoform_id, charge)` pairing (imported libraries).
    can_pair_pfid = False
    if has_pfid and len(targets) == len(decoys):
        t_keys = list(zip(targets["peptidoform_id"].astype(int), targets["charge"].astype(int)))
        d_keys = list(zip(decoys["peptidoform_id"].astype(int), decoys["charge"].astype(int)))
        if len(set(t_keys)) == len(targets) and len(set(d_keys)) == len(decoys) and set(t_keys) == set(d_keys):
            can_pair_pfid = True
            d_by_key = {k: int(cid) for k, cid in zip(d_keys, decoys["candidate_id"])}
            for k, cid in zip(t_keys, targets["candidate_id"]):
                pair_map[int(cid)] = d_by_key[k]

    if can_pair_pfid:
        log(f"predicted library: {len(targets)} target/decoy pairs paired on (peptidoform_id, charge)")
        return targets, pair_map, True

    # Strategy 2: FASTA-built `(base_peptide_id, charge, mod_composition)` pairing (`second_pass::plan_rows`).
    if "base_peptide_id" not in pred_prec.columns:
        raise SystemExit(
            "predicted library decoys do not share (peptidoform_id, charge) and table lacks base_peptide_id"
        )
    groups: dict[tuple[int, int, tuple[int, ...]], tuple[list, list]] = {}
    for cid, bid, chg, pf, mz in zip(
        targets["candidate_id"],
        targets["base_peptide_id"],
        targets["charge"],
        targets["peptidoform"],
        targets["precursor_mz"],
    ):
        key = (int(bid), int(chg), mod_composition(pf))
        groups.setdefault(key, ([], []))[0].append((float(mz), int(cid)))
    for cid, bid, chg, pf, mz in zip(
        decoys["candidate_id"],
        decoys["base_peptide_id"],
        decoys["charge"],
        decoys["peptidoform"],
        decoys["precursor_mz"],
    ):
        key = (int(bid), int(chg), mod_composition(pf))
        groups.setdefault(key, ([], []))[1].append((float(mz), int(cid)))

    unpaired = 0
    off_mass = 0
    for key, (ts, ds) in groups.items():
        ts.sort()
        ds.sort()
        if len(ts) != len(ds):
            unpaired += abs(len(ts) - len(ds))
            n = min(len(ts), len(ds))
        else:
            n = len(ts)
        for i in range(n):
            tmz, tcid = ts[i]
            dmz, dcid = ds[i]
            if abs(tmz - dmz) > _PAIR_MZ_TOL:
                off_mass += 1
            pair_map[tcid] = dcid

    if unpaired or off_mass:
        raise SystemExit(
            f"predicted library FASTA pairing failed: {unpaired} unpaired row(s), "
            f"{off_mass} pair(s) with |delta precursor_mz| > {_PAIR_MZ_TOL}"
        )
    log(
        f"predicted library: {len(targets)} target/decoy pairs paired on "
        "(base_peptide_id, charge, mod_composition)"
    )
    return targets, pair_map, True


def clean_empirical_fragments(
    emp_frag_path: str,
    allowed_cids: np.ndarray,
    mz_min: float = 0.0,
    mz_max: float = 0.0,
    max_frags: int = 0,
) -> dict[int, pd.DataFrame]:
    """Read, filter, deduplicate, cap, and uniformly max-normalize empirical MS2 fragments."""
    if len(allowed_cids) == 0:
        return {}
    max_cid = int(allowed_cids.max())
    want = np.zeros(max_cid + 1, dtype=bool)
    want[allowed_cids.astype(np.int64)] = True

    parts = []
    pf = pq.ParquetFile(emp_frag_path, pre_buffer=False)
    try:
        cols = list(pf.schema_arrow.names)
        missing = [c for c in _REQ_FRAG if c not in cols]
        if missing:
            raise SystemExit(f"empirical fragments {emp_frag_path}: missing column(s) {missing}")
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=list(_REQ_FRAG), use_threads=False)
            cid = t.column("candidate_id").to_numpy().astype(np.int64)
            inside = cid <= max_cid
            sel = np.zeros(cid.size, dtype=bool)
            sel[inside] = want[cid[inside]]
            if not sel.any():
                continue
            df = t.filter(pa.array(sel)).to_pandas(use_threads=False)
            ion = df["ion_type"].astype(str).str.lower()
            fc = df["frag_charge"].to_numpy().astype(np.int64)
            inten = df["predicted_intensity"].to_numpy().astype(np.float64)
            mz = df["mz"].to_numpy().astype(np.float64)
            keep = (
                ion.isin(["b", "y"]).to_numpy()
                & np.isin(fc, (1, 2))
                & np.isfinite(inten)
                & (inten > 0.0)
                & np.isfinite(mz)
                & (mz > 0.0)
            )
            if mz_min > 0.0:
                keep &= mz >= mz_min
            if mz_max > 0.0:
                keep &= mz <= mz_max
            if not keep.any():
                continue
            sub = df.loc[keep].copy()
            sub["ion_type"] = ion.loc[keep].to_numpy()
            parts.append(sub)
    finally:
        pf.close()

    if not parts:
        return {}

    all_emp = pd.concat(parts, ignore_index=True)
    # Deduplicate (candidate_id, ion_type, ordinal, frag_charge) keeping max intensity.
    all_emp = all_emp.sort_values(
        ["candidate_id", "predicted_intensity", "ion_type", "ordinal", "frag_charge"],
        ascending=[True, False, True, True, True],
        kind="mergesort",
    )
    all_emp = all_emp.drop_duplicates(
        subset=["candidate_id", "ion_type", "ordinal", "frag_charge"], keep="first"
    )
    if max_frags > 0:
        all_emp["_rk"] = all_emp.groupby("candidate_id").cumcount()
        all_emp = all_emp[all_emp["_rk"] < max_frags].drop(columns=["_rk"])

    # Uniform max-normalization across z1 and z2 together per precursor.
    mx = all_emp.groupby("candidate_id")["predicted_intensity"].transform("max").to_numpy()
    all_emp["predicted_intensity"] = (
        all_emp["predicted_intensity"].to_numpy(dtype=np.float64) / mx
    ).astype(np.float32)

    ord_col = all_emp["ordinal"].to_numpy(dtype=np.int32)
    fc_col = all_emp["frag_charge"].to_numpy(dtype=np.int32)
    ion_col = all_emp["ion_type"].astype(str).to_numpy()
    names = [
        f"{it}{o}^{c}" if c > 1 else f"{it}{o}" for it, o, c in zip(ion_col, ord_col, fc_col)
    ]
    all_emp["name"] = names
    all_emp = all_emp.sort_values(
        ["candidate_id", "ion_type", "ordinal", "frag_charge"], kind="mergesort"
    ).reset_index(drop=True)

    out: dict[int, pd.DataFrame] = {}
    cids = all_emp["candidate_id"].to_numpy(dtype=np.int64)
    bounds = np.flatnonzero(np.r_[True, cids[1:] != cids[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        out[int(cids[a])] = all_emp.iloc[a:b].drop(columns=["candidate_id"]).reset_index(drop=True)
    return out


def collect_pred_fragments_for(pred_frag_path: str, cids: set[int]) -> dict[int, pd.DataFrame]:
    """Read predicted fragments only for the requested `candidate_id`s."""
    if not cids:
        return {}
    max_cid = max(cids)
    want = np.zeros(max_cid + 1, dtype=bool)
    want[np.fromiter(cids, dtype=np.int64)] = True

    parts = []
    pf = pq.ParquetFile(pred_frag_path, pre_buffer=False)
    try:
        cols = list(pf.schema_arrow.names)
        missing = [c for c in _REQ_FRAG if c not in cols]
        if missing:
            raise SystemExit(f"predicted fragments {pred_frag_path}: missing column(s) {missing}")
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=list(_REQ_FRAG), use_threads=False)
            cid = t.column("candidate_id").to_numpy().astype(np.int64)
            inside = cid <= max_cid
            sel = np.zeros(cid.size, dtype=bool)
            sel[inside] = want[cid[inside]]
            if sel.any():
                parts.append(t.filter(pa.array(sel)).to_pandas(use_threads=False))
    finally:
        pf.close()

    if not parts:
        return {}
    df = pd.concat(parts, ignore_index=True)
    df = df.sort_values("candidate_id", kind="mergesort").reset_index(drop=True)
    out: dict[int, pd.DataFrame] = {}
    arr = df["candidate_id"].to_numpy(dtype=np.int64)
    bounds = np.flatnonzero(np.r_[True, arr[1:] != arr[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        out[int(arr[a])] = df.iloc[a:b].drop(columns=["candidate_id"]).reset_index(drop=True)
    return out


def fragment_cosine(emp_df: pd.DataFrame, pred_df: pd.DataFrame) -> float:
    """Cosine similarity between empirical and predicted fragment intensities by `(ion, ord, z)`."""
    e_map = {
        (str(it).lower(), int(o), int(z)): float(v)
        for it, o, z, v in zip(
            emp_df["ion_type"], emp_df["ordinal"], emp_df["frag_charge"], emp_df["predicted_intensity"]
        )
        if np.isfinite(v) and v > 0.0
    }
    p_map = {
        (str(it).lower(), int(o), int(z)): float(v)
        for it, o, z, v in zip(
            pred_df["ion_type"],
            pred_df["ordinal"],
            pred_df["frag_charge"],
            pred_df["predicted_intensity"],
        )
        if np.isfinite(v) and v > 0.0
    }
    if not e_map or not p_map:
        return 0.0
    dot = sum(ev * p_map.get(k, 0.0) for k, ev in e_map.items())
    ne = float(np.sqrt(sum(v * v for v in e_map.values())))
    np_ = float(np.sqrt(sum(v * v for v in p_map.values())))
    if ne <= 0.0 or np_ <= 0.0:
        return 0.0
    return float(min(1.0, max(0.0, dot / (ne * np_))))


def trim_decoy_fragments(
    decoy_df: pd.DataFrame, target_z1: int, target_z2: int
) -> pd.DataFrame:
    """Trim a decoy's predicted fragments to match target `(z1, z2)` counts, then max-normalize."""
    if decoy_df.empty:
        return decoy_df
    df = decoy_df.copy()
    inten = df["predicted_intensity"].to_numpy(dtype=np.float64)
    keep = np.isfinite(inten) & (inten > 0.0)
    df = df.loc[keep].copy()
    if df.empty:
        return df

    target_total = int(target_z1) + int(target_z2)
    df = df.sort_values(
        ["predicted_intensity", "ion_type", "ordinal", "frag_charge"],
        ascending=[False, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    if len(df) > target_total > 0:
        fc = df["frag_charge"].to_numpy(dtype=np.int64)
        idx_z1 = np.flatnonzero(fc == 1)[:target_z1]
        idx_z2 = np.flatnonzero(fc == 2)[:target_z2]
        picked = np.concatenate([idx_z1, idx_z2])
        if picked.size < target_total:
            mask = np.ones(len(df), dtype=bool)
            mask[picked] = False
            rest = np.flatnonzero(mask)[: target_total - picked.size]
            picked = np.concatenate([picked, rest])
        picked.sort()
        df = df.iloc[picked].reset_index(drop=True)

    mx = float(df["predicted_intensity"].max())
    if mx > 0.0:
        df["predicted_intensity"] = (
            df["predicted_intensity"].to_numpy(dtype=np.float64) / mx
        ).astype(np.float32)
    return df.sort_values(["ion_type", "ordinal", "frag_charge"], kind="mergesort").reset_index(
        drop=True
    )


def _reverse_or_scramble_sequence(
    target_pf: str, all_target_il: set[str], decoy_owner: dict[str, str], prefer_scramble: bool = False
) -> str | None:
    """Build a collision-free reversed/scrambled decoy peptidoform for `target_pf`."""
    nt = mrd.nterm(target_pf)
    toks = mrd.parse(target_pf)
    if not mrd.valid(toks, nt):
        return None
    source = mrd.stripped(toks)
    gen = mrd.splitmix(mrd.stable_seed(source) ^ 0xD1CE)
    cand = mrd.scramble(toks, gen) if prefer_scramble else mrd.reverse_keep_cterm(toks)
    tries = 1 if prefer_scramble else 0

    def conflicts(seq: str) -> bool:
        key = il_key(seq)
        owner = decoy_owner.get(key)
        return key in all_target_il or (owner is not None and owner != source)

    while conflicts(mrd.stripped(cand)) and tries < mrd.MAX_TRIES:
        cand = mrd.scramble(toks, gen)
        tries += 1
    if conflicts(mrd.stripped(cand)):
        return None
    decoy_owner.setdefault(il_key(mrd.stripped(cand)), source)
    return "DECOY_" + mrd.to_pform(cand, nt)


def _read_worker_intensities(out_pq: str) -> dict[int, pd.DataFrame]:
    """Read `(id, ion_type, ordinal, frag_charge, intensity)` output of peptdeep/ms2pip workers."""
    t = read_parquet_table(out_pq)
    if t.num_rows == 0:
        return {}
    df = t.to_pandas(use_threads=False)
    df = df.sort_values("id", kind="mergesort").reset_index(drop=True)
    ids = df["id"].to_numpy(dtype=np.int64)
    bounds = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1], True])
    return {
        int(ids[a]): df.iloc[a:b].drop(columns=["id"]).reset_index(drop=True)
        for a, b in zip(bounds[:-1], bounds[1:])
    }


def predict_extra_decoys(
    decoys_meta: pd.DataFrame, work_dir: str, args: argparse.Namespace, log=print
) -> dict[int, pd.DataFrame]:
    """Predict MS2 intensities ONLY for new empirical-only decoys / colliding re-scrambled decoys.

    `decoys_meta` columns: `req_id`, `peptidoform` (starts with `DECOY_`), `charge`,
    `precursor_mz`, `mz_placeholder`. Returns `{req_id: DataFrame(mz, predicted_intensity,
    name, ion_type, ordinal, frag_charge)}`.
    """
    if decoys_meta.empty:
        return {}
    pred_dir = os.path.join(work_dir, "extra_decoy_prediction")
    os.makedirs(pred_dir, exist_ok=True)
    for old in glob.glob(os.path.join(pred_dir, "extra_decoy*")):
        if os.path.isfile(old):
            os.remove(old)

    predictor = args.decoy_predictor
    stripped_pfs = [strip_decoy(pf) for pf in decoys_meta["peptidoform"]]
    req_ids = decoys_meta["req_id"].to_numpy(dtype=np.int64)
    charges = decoys_meta["charge"].to_numpy(dtype=np.int32)

    raw_intensities: dict[int, pd.DataFrame] = {}

    if predictor == "diann":
        if not args.diann:
            raise SystemExit("--decoy-predictor diann requires --diann <exe>")
        tsv_path = os.path.join(pred_dir, "extra_decoys.tsv")
        seen_pair: dict[tuple[str, int], int] = {}
        with open(tsv_path, "w", encoding="utf-8") as fh:
            fh.write(
                "ModifiedPeptide\tStrippedPeptide\tPrecursorCharge\tPrecursorMz\tFragmentMz\t"
                "RelativeIntensity\tFragmentType\tFragmentSeriesNumber\tFragmentCharge\t"
                "ProteinId\tiRT\n"
            )
            for rid, spf, z, pmz, fmz in zip(
                req_ids,
                stripped_pfs,
                charges,
                decoys_meta["precursor_mz"],
                decoys_meta["mz_placeholder"],
            ):
                k = (spf, int(z))
                if k in seen_pair:
                    continue
                seen_pair[k] = int(rid)
                fh.write(
                    f"{predict_decoys.to_diann(spf)}\t{stripped(spf)}\t{int(z)}\t{pmz:.6f}\t"
                    f"{fmz:.6f}\t1\ty\t1\t1\tDECOYSET\t0\n"
                )
        mods = predict_decoys.diann_mods(decoys_meta["peptidoform"].unique())
        out = predict_decoys.run_diann(
            [
                args.diann,
                "--lib",
                tsv_path,
                "--predictor",
                "--gen-spec-lib",
                "--out-lib",
                os.path.join(pred_dir, "extra_decoys"),
                "--threads",
                str(args.threads),
                *predict_decoys.mod_args(mods),
            ]
        )
        predict_decoys.check_diann_output(out, mods)
        parquet = predict_decoys.find_parquet(pred_dir, "extra_decoys")
        if parquet is None:
            speclib = sorted(glob.glob(os.path.join(pred_dir, "extra_decoys*.speclib")))
            if not speclib:
                raise SystemExit(f"DIA-NN wrote neither parquet nor speclib in {pred_dir}")
            parquet = os.path.join(pred_dir, "extra_decoys.parquet")
            _run_cmd(
                [
                    args.diann,
                    "--lib",
                    speclib[0],
                    "--gen-spec-lib",
                    "--out-lib",
                    parquet,
                    "--threads",
                    str(args.threads),
                    *predict_decoys.mod_args(mods),
                ],
                log=log,
            )
        pp = os.path.join(pred_dir, "extra_pred_prec.parquet")
        pfr = os.path.join(pred_dir, "extra_pred_frag.parquet")
        imp = [sys.executable, os.path.join(HERE, "import_diann_lib.py"), parquet, pp, pfr, "--no-annotations"]
        keep = args.keep_unimod or ",".join(
            str(predict_decoys.TO_UNIMOD[n]) for n in predict_decoys.mods_in(decoys_meta["peptidoform"])
        )
        if keep:
            imp += ["--keep-unimod", keep]
        _run_cmd(imp, log=log)
        imp_prec = read_parquet_df(pp, columns=["candidate_id", "peptidoform", "charge"])
        imp_map = {
            (str(pf), int(z)): int(cid)
            for cid, pf, z in zip(imp_prec["candidate_id"], imp_prec["peptidoform"], imp_prec["charge"])
        }
        imp_frags = collect_pred_fragments_for(pfr, set(imp_map.values()))
        for rid, spf, z in zip(req_ids, stripped_pfs, charges):
            cid = imp_map.get((spf, int(z)))
            if cid is not None and cid in imp_frags:
                df = imp_frags[cid][["ion_type", "ordinal", "frag_charge", "predicted_intensity"]].rename(
                    columns={"predicted_intensity": "intensity"}
                )
                raw_intensities[int(rid)] = df

    elif predictor in ("peptdeep", "ms2pip"):
        py_exe = args.peptdeep_python if predictor == "peptdeep" else args.ms2pip_python
        if not py_exe:
            raise SystemExit(
                f"--decoy-predictor {predictor} requires --{predictor}-python <python_exe>"
            )
        in_pq = os.path.join(pred_dir, "worker_in.parquet")
        out_pq = os.path.join(pred_dir, "worker_out.parquet")
        req_tbl = pa.table(
            {
                "id": pa.array(req_ids.astype(np.uint32), pa.uint32()),
                "peptidoform": pa.array(stripped_pfs, pa.string()),
                "charge": pa.array(charges.astype(np.int32), pa.int32()),
            }
        )
        pq.write_table(narrow_table(req_tbl), in_pq, compression="snappy")
        if predictor == "peptdeep":
            cmd = [
                py_exe,
                os.path.join(HERE, "peptdeep_worker.py"),
                in_pq,
                out_pq,
                args.peptdeep_model,
                str(args.peptdeep_nce),
                args.peptdeep_instrument,
                str(args.threads),
            ]
        else:
            cmd = [
                py_exe,
                os.path.join(HERE, "ms2pip_worker.py"),
                in_pq,
                out_pq,
                args.ms2pip_model,
                str(args.threads),
            ]
        _run_cmd(cmd, log=log)
        raw_intensities = _read_worker_intensities(out_pq)
    else:
        raise SystemExit(f"unsupported decoy predictor: {predictor!r}")

    # Convert predicted (ion_type, ordinal, frag_charge, intensity) into full fragment tables
    # using MuMDIA's exact monoisotopic b/y mass calculator (`make_reverse_decoys`).
    out: dict[int, pd.DataFrame] = {}
    for rid, pf in zip(req_ids, decoys_meta["peptidoform"]):
        rid_i = int(rid)
        df = raw_intensities.get(rid_i)
        if df is None or df.empty:
            continue
        toks = mrd.parse(pf)
        nt = mrd.nterm(pf)
        if not mrd.valid(toks, nt):
            continue
        df = df.copy()
        ion_col = df["ion_type"].astype(str).str.lower().to_numpy()
        ord_col = df["ordinal"].to_numpy(dtype=np.int64)
        fc_col = df["frag_charge"].to_numpy(dtype=np.int64)
        inten_col = df["intensity"].to_numpy(dtype=np.float64)
        L = len(toks)
        valid = (
            np.isin(ion_col, ("b", "y"))
            & (ord_col >= 1)
            & (ord_col < L)
            & np.isin(fc_col, (1, 2))
            & np.isfinite(inten_col)
            & (inten_col > 0.0)
        )
        if not valid.any():
            continue
        ion_col, ord_col, fc_col, inten_col = (
            ion_col[valid],
            ord_col[valid],
            fc_col[valid],
            inten_col[valid],
        )
        mzs = np.array(
            [mrd.frag_mz(toks, it, int(o), int(z), nt) for it, o, z in zip(ion_col, ord_col, fc_col)],
            dtype=np.float64,
        )
        mz_keep = np.isfinite(mzs) & (mzs > 0.0)
        if args.fragment_mz_min > 0.0:
            mz_keep &= mzs >= args.fragment_mz_min
        if args.fragment_mz_max > 0.0:
            mz_keep &= mzs <= args.fragment_mz_max
        if not mz_keep.any():
            continue
        ion_col, ord_col, fc_col, inten_col, mzs = (
            ion_col[mz_keep],
            ord_col[mz_keep],
            fc_col[mz_keep],
            inten_col[mz_keep],
            mzs[mz_keep],
        )
        mx = float(inten_col.max())
        if mx <= 0.0:
            continue
        names = [
            f"{it}{o}^{c}" if c > 1 else f"{it}{o}"
            for it, o, c in zip(ion_col, ord_col, fc_col)
        ]
        out[rid_i] = pd.DataFrame(
            {
                "mz": mzs,
                "predicted_intensity": (inten_col / mx).astype(np.float32),
                "name": names,
                "ion_type": ion_col,
                "ordinal": ord_col.astype(np.int32),
                "frag_charge": fc_col.astype(np.int32),
            }
        )
    return out


def _quantiles(vals: list[float]) -> dict[str, float] | None:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 5),
        "p10": round(float(np.percentile(arr, 10)), 5),
        "p25": round(float(np.percentile(arr, 25)), 5),
        "median": round(float(np.median(arr)), 5),
        "p75": round(float(np.percentile(arr, 75)), 5),
        "p90": round(float(np.percentile(arr, 90)), 5),
    }


def _emit_warnings(warnings_list: list[str]) -> None:
    for w in warnings_list:
        print(w, file=sys.stderr, flush=True)


def run_merge(args: argparse.Namespace, log=print) -> dict:
    """Execute the empirical + predicted hybrid merge and return the summary dictionary."""
    work_dir = args.work_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.out_precursors)), "merge_work"
    )
    os.makedirs(work_dir, exist_ok=True)
    out_dir = os.path.dirname(os.path.abspath(args.out_precursors))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    frag_dir = os.path.dirname(os.path.abspath(args.out_fragments))
    if frag_dir:
        os.makedirs(frag_dir, exist_ok=True)

    # 1. Resolve empirical library paths.
    if args.empirical_diann:
        emp_prec_path, emp_frag_path = import_diann_empirical(
            args.empirical_diann, work_dir, keep_unimod=args.keep_unimod, log=log
        )
    else:
        emp_prec_path, emp_frag_path = args.empirical_precursors, args.empirical_fragments

    # 2. Load predicted & empirical precursor tables.
    pred_all = load_precursor_table(args.predicted_precursors, "predicted")
    pred_targets, pair_map, has_decoys = pair_predicted_library(pred_all, log=log)

    if args.empirical_only == "keep" and has_decoys and args.decoy_predictor == "none":
        raise SystemExit(
            "--empirical-only keep on a target+decoy predicted library requires predicting decoys "
            "for empirical-only entries: specify --decoy-predictor diann|peptdeep|ms2pip, or pass "
            "--empirical-only drop"
        )

    emp_all = load_precursor_table(emp_prec_path, "empirical")
    emp_targets = emp_all[emp_all["label"].astype(str) == "target"].copy().reset_index(drop=True)
    if emp_targets.empty:
        raise SystemExit("empirical library contains no target precursors")
    emp_dup = emp_targets.duplicated(["peptidoform", "charge"])
    if emp_dup.any():
        raise SystemExit(
            f"empirical library has {int(emp_dup.sum())} duplicate target (peptidoform, charge) key(s)"
        )

    report_keys = (
        load_emp_report_keys(args.emp_report, args.max_emp_q, args.emp_q_col, log=log)
        if args.emp_report
        else None
    )

    # 3. Clean empirical MS2 spectra and apply `--emp-report` + `--min-emp-fragments` admission.
    emp_cids = emp_targets["candidate_id"].to_numpy(dtype=np.int64)
    if report_keys is not None:
        pass_rep = np.array(
            [
                (str(pf), int(z)) in report_keys
                for pf, z in zip(emp_targets["peptidoform"], emp_targets["charge"])
            ],
            dtype=bool,
        )
    else:
        pass_rep = np.ones(len(emp_targets), dtype=bool)
    n_rejected_report = int((~pass_rep).sum())
    cleaned_emp = clean_empirical_fragments(
        emp_frag_path,
        emp_cids[pass_rep],
        mz_min=args.fragment_mz_min,
        mz_max=args.fragment_mz_max,
        max_frags=args.max_emp_fragments,
    )

    admitted_emp_frags: dict[int, pd.DataFrame] = {}
    n_rejected_min_frags = 0
    for cid, pass_q in zip(emp_cids, pass_rep):
        if not pass_q:
            continue
        fr = cleaned_emp.get(int(cid))
        if fr is None or len(fr) < args.min_emp_fragments:
            n_rejected_min_frags += 1
            continue
        admitted_emp_frags[int(cid)] = fr

    # 4. Partition predicted targets into Tier 0 (empirical MS2) vs Tier 1 (predicted MS2).
    pred_idx_of = {
        (str(pf), int(z)): i
        for i, (pf, z) in enumerate(zip(pred_targets["peptidoform"], pred_targets["charge"]))
    }
    shared_pairs: list[tuple[int, int]] = []  # (emp_row_idx, pred_target_row_idx)
    emp_only_rows: list[int] = []
    for ei, (pf, z) in enumerate(zip(emp_targets["peptidoform"], emp_targets["charge"])):
        ecid = int(emp_targets["candidate_id"].iloc[ei])
        if ecid not in admitted_emp_frags:
            continue
        pi = pred_idx_of.get((str(pf), int(z)))
        if pi is not None:
            shared_pairs.append((ei, pi))
        else:
            emp_only_rows.append(ei)

    # Fetch predicted fragments ONLY for shared targets (for cosine filter/logging) and
    # paired Tier-0 decoys (for fragment-count matching).
    need_pred_frags: set[int] = set()
    for _, pi in shared_pairs:
        pt_cid = int(pred_targets["candidate_id"].iloc[pi])
        need_pred_frags.add(pt_cid)
        if has_decoys:
            need_pred_frags.add(pair_map[pt_cid])
    pred_frag_cache = collect_pred_fragments_for(args.predicted_fragments, need_pred_frags)

    cosines: list[float] = []
    admitted_shared: list[tuple[int, int]] = []
    n_rejected_cosine = 0
    for ei, pi in shared_pairs:
        ecid = int(emp_targets["candidate_id"].iloc[ei])
        pt_cid = int(pred_targets["candidate_id"].iloc[pi])
        efr = admitted_emp_frags[ecid]
        pfr = pred_frag_cache.get(pt_cid)
        if pfr is not None and not pfr.empty:
            cos = fragment_cosine(efr, pfr)
            cosines.append(cos)
            if args.min_pred_cosine > 0.0 and cos < args.min_pred_cosine:
                n_rejected_cosine += 1
                continue
        admitted_shared.append((ei, pi))

    # Build maps for shared Tier-0 targets & decoys.
    # For each shared entry, store replacement fragment DataFrame keyed by predicted old_cid.
    in_mem_frags: dict[int, pd.DataFrame] = {}  # indexed by a unique in-mem key >= 0 or tag
    tier_by_pred_target_cid: dict[int, int] = {}
    replaced_pred_rows: set[int] = set()
    for ei, pi in admitted_shared:
        ecid = int(emp_targets["candidate_id"].iloc[ei])
        pt_cid = int(pred_targets["candidate_id"].iloc[pi])
        efr = admitted_emp_frags[ecid]
        replaced_pred_rows.add(pi)
        tier_by_pred_target_cid[pt_cid] = 0
        in_mem_frags[pt_cid] = efr
        if has_decoys:
            dcid = pair_map[pt_cid]
            dfr = pred_frag_cache.get(dcid)
            if dfr is None or dfr.empty:
                raise SystemExit(f"predicted decoy {dcid} has no fragments in {args.predicted_fragments}")
            if args.decoy_fragments == "match":
                fc = efr["frag_charge"].to_numpy(dtype=np.int64)
                n_z1 = int((fc == 1).sum())
                n_z2 = int((fc == 2).sum())
                dfr = trim_decoy_fragments(dfr, n_z1, n_z2)
            in_mem_frags[dcid] = dfr

    # 5. Prepare retained predicted rows (with original `candidate_id` kept as `_orig_cid`).
    ann = has_annotation_columns(emp_all.columns) or has_annotation_columns(pred_all.columns)
    has_im = "predicted_im" in pred_all.columns
    irt_vals = pred_targets["predicted_irt"].to_numpy(dtype=np.float64)
    finite_irt = irt_vals[np.isfinite(irt_vals)]
    placeholder_irt = float(np.median(finite_irt)) if finite_irt.size else 0.0

    pred_decoys_by_cid = {}
    if has_decoys:
        dec_df = pred_all[pred_all["label"].astype(str) == "decoy"]
        pred_decoys_by_cid = {
            int(cid): idx for idx, cid in enumerate(dec_df["candidate_id"])
        }
        dec_df = dec_df.reset_index(drop=True)
    else:
        dec_df = pred_all.iloc[0:0].copy()

    # Build normalized target+decoy list entries for existing predicted targets (+ their paired decoys).
    kept_emp_only_indices = emp_only_rows if args.empirical_only == "keep" else []

    # 6. Resolve `--empirical-only keep` + decoy no-overlap checks if applicable.
    all_target_pforms = list(pred_targets["peptidoform"].astype(str)) + [
        str(emp_targets["peptidoform"].iloc[ei]) for ei in kept_emp_only_indices
    ]
    all_target_il = {il_key(stripped(pf)) for pf in all_target_pforms}

    decoy_owner: dict[str, str] = {}
    colliding_pred_rows: list[int] = []
    if has_decoys:
        dec_pforms = dec_df["peptidoform"].astype(str).to_numpy()
        for row_idx, (tcid, t_pf) in enumerate(
            zip(pred_targets["candidate_id"].astype(int), pred_targets["peptidoform"].astype(str))
        ):
            dcid = pair_map[tcid]
            d_pf = dec_pforms[pred_decoys_by_cid[dcid]]
            d_seq = stripped(d_pf)
            if il_key(d_seq) in all_target_il:
                colliding_pred_rows.append(row_idx)
            else:
                decoy_owner.setdefault(il_key(d_seq), stripped(t_pf))

    # Build metadata for extra decoys (empirical-only + colliding existing predicted decoys).
    extra_decoy_reqs: list[dict] = []
    next_synth_id = int(pred_all["candidate_id"].max()) + 1

    # Handle colliding existing predicted decoys (can only occur if empirical-only targets collided with them).
    rescramble_map: dict[int, tuple[int, str]] = {}  # target_old_cid -> (synth_decoy_cid, new_decoy_pf)
    colliding_pred_target_cids = [
        int(pred_targets["candidate_id"].iloc[ri]) for ri in colliding_pred_rows
    ]
    for row_idx in colliding_pred_rows:
        t_row = pred_targets.iloc[row_idx]
        tcid = int(t_row["candidate_id"])
        new_dpf = _reverse_or_scramble_sequence(
            str(t_row["peptidoform"]), all_target_il, decoy_owner, prefer_scramble=True
        )
        if new_dpf is None:
            continue  # Dropped below along with target
        dcid = pair_map[tcid]
        synth_cid = next_synth_id
        next_synth_id += 1
        rescramble_map[tcid] = (synth_cid, new_dpf)
        # Need fragment count target if matching (Tier 0 empirical or existing target n_fragments).
        if tcid in in_mem_frags:
            tfr = in_mem_frags[tcid]
            n_z1 = int((tfr["frag_charge"].to_numpy() == 1).sum())
            n_z2 = int((tfr["frag_charge"].to_numpy() == 2).sum())
        else:
            n_z1 = int(t_row["n_fragments"])
            n_z2 = 0
        extra_decoy_reqs.append(
            {
                "req_id": synth_cid,
                "kind": "rescramble",
                "target_cid": tcid,
                "peptidoform": new_dpf,
                "charge": int(t_row["charge"]),
                "precursor_mz": float(t_row["precursor_mz"]),
                "mz_placeholder": float(t_row["precursor_mz"]),
                "target_z1": n_z1,
                "target_z2": n_z2,
            }
        )

    # Empirical-only entries.
    emp_only_records: list[tuple[int, int, str | None, int | None]] = []
    dropped_emp_only_collision = 0
    for ei in kept_emp_only_indices:
        row = emp_targets.iloc[ei]
        ecid = int(row["candidate_id"])
        efr = admitted_emp_frags[ecid]
        t_synth = next_synth_id
        next_synth_id += 1
        if has_decoys:
            dpf = _reverse_or_scramble_sequence(
                str(row["peptidoform"]), all_target_il, decoy_owner, prefer_scramble=False
            )
            if dpf is None:
                dropped_emp_only_collision += 1
                continue
            d_synth = next_synth_id
            next_synth_id += 1
            fc = efr["frag_charge"].to_numpy(dtype=np.int64)
            extra_decoy_reqs.append(
                {
                    "req_id": d_synth,
                    "kind": "emp_only",
                    "target_cid": t_synth,
                    "peptidoform": dpf,
                    "charge": int(row["charge"]),
                    "precursor_mz": float(row["precursor_mz"]),
                    "mz_placeholder": float(efr["mz"].iloc[0]),
                    "target_z1": int((fc == 1).sum()),
                    "target_z2": int((fc == 2).sum()),
                }
            )
            emp_only_records.append((ei, t_synth, dpf, d_synth))
        else:
            emp_only_records.append((ei, t_synth, None, None))

    extra_decoy_frags: dict[int, pd.DataFrame] = {}
    if extra_decoy_reqs:
        req_df = pd.DataFrame(extra_decoy_reqs)
        extra_decoy_frags = predict_extra_decoys(req_df, work_dir, args, log=log)
        for req in extra_decoy_reqs:
            rid = req["req_id"]
            dfr = extra_decoy_frags.get(rid)
            if dfr is None or dfr.empty:
                continue
            if args.decoy_fragments == "match":
                dfr = trim_decoy_fragments(dfr, req["target_z1"], req["target_z2"])
            extra_decoy_frags[rid] = dfr

    # Drop any pair whose re-scrambled or empirical-only decoy failed prediction/collision.
    dropped_colliding_pred = set(colliding_pred_target_cids) - {
        req["target_cid"]
        for req in extra_decoy_reqs
        if req["kind"] == "rescramble" and req["req_id"] in extra_decoy_frags and not extra_decoy_frags[req["req_id"]].empty
    }
    if dropped_colliding_pred:
        log(f"collision guard: dropped {len(dropped_colliding_pred)} predicted pair(s) colliding with new targets")

    kept_emp_only_records = []
    for ei, t_synth, dpf, d_synth in emp_only_records:
        if d_synth is not None:
            dfr = extra_decoy_frags.get(d_synth)
            if dfr is None or dfr.empty:
                dropped_emp_only_collision += 1
                continue
        ecid = int(emp_targets["candidate_id"].iloc[ei])
        in_mem_frags[t_synth] = admitted_emp_frags[ecid]
        if d_synth is not None:
            in_mem_frags[d_synth] = extra_decoy_frags[d_synth]
        kept_emp_only_records.append((ei, t_synth, dpf, d_synth))

    for req in extra_decoy_reqs:
        if req["kind"] == "rescramble" and req["target_cid"] not in dropped_colliding_pred:
            in_mem_frags[req["req_id"]] = extra_decoy_frags[req["req_id"]]

    # 7. Assemble unified precursor table (targets + paired decoys) vectorized.
    pt_kept = pred_targets[~pred_targets["candidate_id"].isin(dropped_colliding_pred)].reset_index(
        drop=True
    )
    pt_cids = pt_kept["candidate_id"].to_numpy(dtype=np.int64)
    in_mem_set = set(in_mem_frags)
    n_pt = len(pt_kept)

    prot_series = pt_kept["protein"].fillna("").astype(str).str.strip()
    prot_series = prot_series.where(prot_series != "", "UNASSIGNED")
    pform_arr = pt_kept["peptidoform"].astype(str).to_numpy()

    t_cols = {
        "src_cid": pt_cids,
        "is_in_mem": np.array([int(c) in in_mem_set for c in pt_cids], dtype=bool),
        "pair_id": np.arange(n_pt, dtype=np.int64),
        "peptidoform": pform_arr,
        "charge": pt_kept["charge"].to_numpy(dtype=np.int32),
        "precursor_mz": pt_kept["precursor_mz"].to_numpy(dtype=np.float64),
        "predicted_irt": pt_kept["predicted_irt"].to_numpy(dtype=np.float32),
        "label": np.full(n_pt, "target", dtype=object),
        "protein": prot_series.to_numpy(),
        "library_tier": np.array(
            [tier_by_pred_target_cid.get(int(c), 1) for c in pt_cids], dtype=np.int32
        ),
        "stripped_target": np.array([stripped(pf) for pf in pform_arr], dtype=object),
    }
    if has_im:
        im_arr = pd.to_numeric(pt_kept["predicted_im"], errors="coerce").to_numpy(dtype=np.float64)
        im_arr = np.where(np.isfinite(im_arr), im_arr, np.nan)
        t_cols["predicted_im"] = im_arr
    if ann:
        for c in ANNOTATION_COLUMNS:
            if c in pt_kept.columns:
                t_cols[c] = pt_kept[c].fillna("").astype(str).to_numpy()
            else:
                t_cols[c] = np.full(n_pt, "", dtype=object)

    t_df = pd.DataFrame(t_cols)
    parts = [t_df]

    if has_decoys:
        dec_pforms_arr = dec_df["peptidoform"].astype(str).to_numpy()
        d_src_cids = np.empty(n_pt, dtype=np.int64)
        d_pforms = np.empty(n_pt, dtype=object)
        d_in_mem = np.zeros(n_pt, dtype=bool)
        for i, tcid in enumerate(pt_cids):
            tcid_i = int(tcid)
            if tcid_i in rescramble_map:
                dcid, dpf = rescramble_map[tcid_i]
                d_src_cids[i] = dcid
                d_pforms[i] = dpf
                d_in_mem[i] = True
            else:
                dcid = pair_map[tcid_i]
                d_src_cids[i] = dcid
                d_pforms[i] = dec_pforms_arr[pred_decoys_by_cid[dcid]]
                d_in_mem[i] = dcid in in_mem_set

        d_df = t_df.copy()
        d_df["src_cid"] = d_src_cids
        d_df["is_in_mem"] = d_in_mem
        d_df["peptidoform"] = d_pforms
        d_df["label"] = "decoy"
        d_df["protein"] = "DECOY_" + t_df["protein"].astype(str)
        parts.append(d_df)

    if kept_emp_only_records:
        emp_rows_list: list[dict] = []
        pair_counter = n_pt
        for ei, t_synth, dpf, d_synth in kept_emp_only_records:
            er = emp_targets.iloc[ei]
            prot = str(er["protein"]).strip() or "UNASSIGNED"
            ann_vals = (
                tuple("" if c not in er or pd.isna(er[c]) else str(er[c]) for c in ANNOTATION_COLUMNS)
                if ann
                else ()
            )
            t_rec = {
                "src_cid": t_synth,
                "is_in_mem": True,
                "pair_id": pair_counter,
                "peptidoform": str(er["peptidoform"]),
                "charge": int(er["charge"]),
                "precursor_mz": float(er["precursor_mz"]),
                "predicted_irt": placeholder_irt,
                "label": "target",
                "protein": prot,
                "library_tier": 0,
                "stripped_target": stripped(str(er["peptidoform"])),
            }
            if has_im:
                t_rec["predicted_im"] = np.nan
            for c, v in zip(ANNOTATION_COLUMNS, ann_vals):
                t_rec[c] = v
            emp_rows_list.append(t_rec)

            if dpf is not None and d_synth is not None:
                d_rec = {
                    "src_cid": d_synth,
                    "is_in_mem": True,
                    "pair_id": pair_counter,
                    "peptidoform": dpf,
                    "charge": int(er["charge"]),
                    "precursor_mz": float(er["precursor_mz"]),
                    "predicted_irt": placeholder_irt,
                    "label": "decoy",
                    "protein": "DECOY_" + prot,
                    "library_tier": 0,
                    "stripped_target": stripped(str(er["peptidoform"])),
                }
                if has_im:
                    d_rec["predicted_im"] = np.nan
                for c, v in zip(ANNOTATION_COLUMNS, ann_vals):
                    d_rec[c] = v
                emp_rows_list.append(d_rec)
            pair_counter += 1
        parts.append(pd.DataFrame.from_records(emp_rows_list))

    merged = pd.concat(parts, ignore_index=True)
    merged = merged.sort_values("precursor_mz", kind="mergesort").reset_index(drop=True)
    merged["candidate_id"] = np.arange(len(merged), dtype=np.uint32)
    merged["peptidoform_id"] = merged["pair_id"].astype(np.uint32)
    merged["base_peptide_id"] = pd.factorize(merged["stripped_target"])[0].astype(np.uint32)

    # Assert strict no-target-overlap invariant when decoys exist.
    if has_decoys:
        t_set = {il_key(s) for s in merged.loc[merged["label"] == "target", "stripped_target"]}
        d_set = {
            il_key(stripped(pf))
            for pf in merged.loc[merged["label"] == "decoy", "peptidoform"]
        }
        overlap = t_set & d_set
        if overlap:
            raise RuntimeError(f"no-overlap invariant violated ({len(overlap)} colliding sequences)")

    # 8. Build source -> destination candidate_id lookup for streamed predicted fragments.
    max_src = int(merged["src_cid"].max())
    stream_mask = ~merged["is_in_mem"].to_numpy(dtype=bool)
    src_to_new = np.full(max_src + 1, -1, dtype=np.int64)
    src_to_new[merged.loc[stream_mask, "src_cid"].to_numpy(dtype=np.int64)] = merged.loc[
        stream_mask, "candidate_id"
    ].to_numpy(dtype=np.int64)
    stream_target_mask = np.zeros(max_src + 1, dtype=bool)
    t_stream = stream_mask & (merged["label"].astype(str) == "target").to_numpy()
    stream_target_mask[merged.loc[t_stream, "src_cid"].to_numpy(dtype=np.int64)] = True

    # 9. Compute exact 0.01 Da fragment cardinality over all merged targets.
    card_bins = np.zeros(MZ_BIN_MAX, dtype=np.int32)
    pf = pq.ParquetFile(args.predicted_fragments, pre_buffer=False)
    try:
        carry_cid = None
        carry_bins: set[int] = set()
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["candidate_id", "mz"], use_threads=False)
            cid = t.column("candidate_id").to_numpy().astype(np.int64)
            inside = cid <= max_src
            sel = np.zeros(cid.size, dtype=bool)
            sel[inside] = stream_target_mask[cid[inside]]
            if not sel.any():
                continue
            scid = cid[sel]
            sbins = mz_bins(t.column("mz").to_numpy()[sel])
            pairs = pd.DataFrame({"c": scid, "b": sbins}).drop_duplicates()
            if carry_cid is not None:
                seen_before = (pairs["c"] == carry_cid) & pairs["b"].isin(carry_bins)
                pairs = pairs[~seen_before]
            np.add.at(card_bins, pairs["b"].to_numpy(), 1)
            last = int(scid[-1])
            last_bins = set(pairs.loc[pairs["c"] == last, "b"].tolist())
            if last == carry_cid:
                carry_bins |= last_bins
            else:
                carry_cid, carry_bins = last, last_bins
    finally:
        pf.close()

    mem_target_srcs = merged.loc[
        merged["is_in_mem"] & (merged["label"].astype(str) == "target"), "src_cid"
    ]
    for src_cid in mem_target_srcs:
        fr = in_mem_frags[int(src_cid)]
        uniq_b = np.unique(mz_bins(fr["mz"].to_numpy()))
        np.add.at(card_bins, uniq_b, 1)

    # 10. Stream out_fragments cleanly, recomputing n_fragments.
    frag_counts = np.zeros(len(merged), dtype=np.int64)
    writer = pq.ParquetWriter(str(args.out_fragments), FRAGMENT_SCHEMA, compression="snappy")
    pf = pq.ParquetFile(args.predicted_fragments, pre_buffer=False)
    try:
        # Stream predicted-only targets & decoys directly from predicted fragments.
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=list(_REQ_FRAG), use_threads=False)
            cid = t.column("candidate_id").to_numpy().astype(np.int64)
            inside = cid <= max_src
            new_cid = np.full(cid.size, -1, dtype=np.int64)
            new_cid[inside] = src_to_new[cid[inside]]
            sel = new_cid >= 0
            if not sel.any():
                continue
            part = t.filter(pa.array(sel))
            dst = new_cid[sel]
            frag_counts += np.bincount(dst, minlength=len(merged))
            bins = mz_bins(part.column("mz").to_numpy())
            tbl = pa.table(
                {
                    "candidate_id": pa.array(dst.astype(np.uint32), pa.uint32()),
                    "mz": part.column("mz").cast(pa.float64()),
                    "predicted_intensity": part.column("predicted_intensity").cast(pa.float32()),
                    "name": part.column("name"),
                    "ion_type": part.column("ion_type"),
                    "ordinal": part.column("ordinal").cast(pa.int32()),
                    "frag_charge": part.column("frag_charge").cast(pa.int32()),
                    "cardinality": pa.array(card_bins[bins], pa.int32()),
                },
                schema=FRAGMENT_SCHEMA,
            )
            writer.write_table(narrow_table(tbl))

        # Write in-memory Tier-0 targets, trimmed Tier-0 decoys, and extra entries.
        mem_parts = []
        mem_rows = merged[merged["is_in_mem"]]
        for src_cid, new_cid in zip(mem_rows["src_cid"], mem_rows["candidate_id"]):
            fr = in_mem_frags[int(src_cid)].copy()
            fr.insert(0, "candidate_id", np.uint32(new_cid))
            frag_counts[int(new_cid)] += len(fr)
            mem_parts.append(fr)
        if mem_parts:
            mem_df = pd.concat(mem_parts, ignore_index=True)
            bins = mz_bins(mem_df["mz"].to_numpy())
            tbl = pa.table(
                {
                    "candidate_id": pa.array(mem_df["candidate_id"].to_numpy(dtype=np.uint32), pa.uint32()),
                    "mz": pa.array(mem_df["mz"].to_numpy(dtype=np.float64), pa.float64()),
                    "predicted_intensity": pa.array(
                        mem_df["predicted_intensity"].to_numpy(dtype=np.float32), pa.float32()
                    ),
                    "name": pa.array(mem_df["name"].astype(str).to_numpy(), pa.string()),
                    "ion_type": pa.array(mem_df["ion_type"].astype(str).to_numpy(), pa.string()),
                    "ordinal": pa.array(mem_df["ordinal"].to_numpy(dtype=np.int32), pa.int32()),
                    "frag_charge": pa.array(mem_df["frag_charge"].to_numpy(dtype=np.int32), pa.int32()),
                    "cardinality": pa.array(card_bins[bins], pa.int32()),
                },
                schema=FRAGMENT_SCHEMA,
            )
            writer.write_table(narrow_table(tbl))
    finally:
        pf.close()
        writer.close()

    if (frag_counts == 0).any():
        raise RuntimeError(f"{int((frag_counts == 0).sum())} merged precursor(s) have 0 fragments")

    merged["n_fragments"] = frag_counts.astype(np.int32)
    order = [
        "candidate_id",
        "peptidoform_id",
        "base_peptide_id",
        "peptidoform",
        "charge",
        "precursor_mz",
        "predicted_irt",
        "label",
        "protein",
        "n_fragments",
        "library_tier",
    ]
    if has_im:
        order.append("predicted_im")
    if ann:
        order += list(ANNOTATION_COLUMNS)

    out_prec = merged[order].copy()
    out_prec["candidate_id"] = out_prec["candidate_id"].astype(np.uint32)
    out_prec["peptidoform_id"] = out_prec["peptidoform_id"].astype(np.uint32)
    out_prec["base_peptide_id"] = out_prec["base_peptide_id"].astype(np.uint32)
    out_prec["charge"] = out_prec["charge"].astype(np.int32)
    out_prec["precursor_mz"] = out_prec["precursor_mz"].astype(np.float64)
    out_prec["predicted_irt"] = out_prec["predicted_irt"].astype(np.float32)
    out_prec["n_fragments"] = out_prec["n_fragments"].astype(np.int32)
    out_prec["library_tier"] = out_prec["library_tier"].astype(np.int32)
    if has_im:
        out_prec["predicted_im"] = pd.to_numeric(out_prec["predicted_im"], errors="coerce").astype(
            np.float64
        )
    for c in ("peptidoform", "label", "protein", *([*ANNOTATION_COLUMNS] if ann else [])):
        out_prec[c] = out_prec[c].astype(str)

    write_engine_parquet(out_prec, args.out_precursors)
    total_frags = sort_fragments_by_candidate(args.out_fragments)
    retire_side_table(args.predicted_precursors, args.out_precursors)

    # 11. Optional post-merge FASTA remap.
    remap_summary = None
    if args.fasta:
        from remap_library import cleavage_rule, remap_files

        if not os.path.isfile(args.fasta):
            raise SystemExit(f"--fasta {args.fasta}: no such file")
        rule = cleavage_rule(args.remap_enzyme, args.remap_cleavage_rule)
        remap_summary = remap_files(
            args.out_precursors,
            args.out_fragments,
            args.out_precursors,
            args.out_fragments,
            args.fasta,
            unmapped=args.remap_unmapped,
            rule=rule,
            log=log,
        )
        out_prec = read_parquet_df(args.out_precursors, columns=["label", "library_tier"])
        total_frags = int(remap_summary["fragments_out"])

    is_target = out_prec["label"] == "target"
    emp_target_count = int((is_target & (out_prec["library_tier"] == 0)).sum())
    pred_target_count = int((is_target & (out_prec["library_tier"] == 1)).sum())
    warnings_list = [FDR_WARNING, RT_WARNING] if emp_target_count > 0 else []
    _emit_warnings(warnings_list)

    summary = {
        "empirical_targets_in": int(len(emp_targets)),
        "predicted_targets_in": int(len(pred_targets)),
        "has_decoys": bool(has_decoys),
        "shared_admitted": int(len(admitted_shared)),
        "empirical_only_candidates": int(len(emp_only_rows)),
        "empirical_only_kept": int(len(kept_emp_only_records)),
        "rejected_report_q": int(n_rejected_report),
        "rejected_min_fragments": int(n_rejected_min_frags),
        "rejected_pred_cosine": int(n_rejected_cosine),
        "dropped_empirical_only_collision": int(dropped_emp_only_collision),
        "dropped_predicted_collision": int(len(dropped_colliding_pred)),
        "out_precursors": int(len(out_prec)),
        "out_targets": int(is_target.sum()),
        "out_decoys": int((~is_target).sum()),
        "targets_with_empirical_spectrum": emp_target_count,
        "targets_with_predicted_spectrum": pred_target_count,
        "out_fragments": int(total_frags),
        "cosine_emp_vs_pred": _quantiles(cosines),
        "warnings": warnings_list,
    }
    if remap_summary is not None:
        summary["fasta_remap"] = remap_summary

    log(
        f"merge: {summary['out_targets']} targets ({emp_target_count} empirical tier-0, "
        f"{pred_target_count} predicted tier-1), {summary['out_decoys']} decoys, "
        f"{summary['out_fragments']} fragments -> {args.out_precursors} / {args.out_fragments}"
    )
    if args.summary:
        with open(args.summary, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--empirical-diann", help="DIA-NN fragment-level library (.parquet or .tsv/.txt)")
    ap.add_argument("--empirical-precursors", help="Imported MuMDIA empirical precursor parquet")
    ap.add_argument("--empirical-fragments", help="Imported MuMDIA empirical fragment parquet")
    ap.add_argument("--predicted-precursors", required=True, help="Predicted MuMDIA precursor parquet")
    ap.add_argument("--predicted-fragments", required=True, help="Predicted MuMDIA fragment parquet")
    ap.add_argument("--out-precursors", required=True)
    ap.add_argument("--out-fragments", required=True)

    ap.add_argument("--min-emp-fragments", type=int, default=6)
    ap.add_argument("--max-emp-fragments", type=int, default=0)
    ap.add_argument("--fragment-mz-min", type=float, default=0.0)
    ap.add_argument("--fragment-mz-max", type=float, default=0.0)
    ap.add_argument("--emp-report", help="Optional DIA-NN report (.parquet or .tsv) to filter empirical precursors")
    ap.add_argument("--max-emp-q", type=float, default=0.01)
    ap.add_argument("--emp-q-col", help="Explicit q-value column name in --emp-report")
    ap.add_argument("--min-pred-cosine", type=float, default=0.0)

    ap.add_argument("--empirical-only", choices=["drop", "keep"], default="drop")
    ap.add_argument(
        "--decoy-predictor",
        choices=["none", "diann", "peptdeep", "ms2pip"],
        default="none",
        help="Predictor for decoys of --empirical-only keep targets (and colliding decoys)",
    )
    ap.add_argument("--diann", help="DIA-NN executable (for --decoy-predictor diann)")
    ap.add_argument("--peptdeep-python", help="Python env for peptdeep_worker.py")
    ap.add_argument("--peptdeep-model", default="generic")
    ap.add_argument("--peptdeep-nce", type=float, default=30.0)
    ap.add_argument("--peptdeep-instrument", default="Lumos")
    ap.add_argument("--ms2pip-python", help="Python env for ms2pip_worker.py")
    ap.add_argument("--ms2pip-model", default="HCD2021")
    ap.add_argument("--keep-unimod", help="Forwarded to import_diann_lib.py")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--decoy-fragments", choices=["match", "all"], default="match")

    ap.add_argument("--fasta", help="Optional FASTA to remap the merged library onto")
    ap.add_argument("--remap-enzyme", default="trypsin_p")
    ap.add_argument("--remap-cleavage-rule", default=None)
    ap.add_argument("--remap-unmapped", choices=["drop", "keep"], default="drop")

    ap.add_argument("--work-dir")
    ap.add_argument("--summary")
    return ap


def validate_args(a: argparse.Namespace) -> None:
    has_diann = bool(a.empirical_diann)
    has_ep = bool(a.empirical_precursors)
    has_ef = bool(a.empirical_fragments)
    if has_ep != has_ef:
        raise SystemExit("--empirical-precursors and --empirical-fragments must be provided together")
    if has_diann == has_ep:
        raise SystemExit(
            "provide either --empirical-diann OR (--empirical-precursors and --empirical-fragments)"
        )
    if a.min_emp_fragments < 1:
        raise SystemExit("--min-emp-fragments must be >= 1")
    if a.max_emp_fragments < 0:
        raise SystemExit("--max-emp-fragments must be >= 0")


def main(argv=None) -> None:
    ap = build_parser()
    a = ap.parse_args(argv)
    validate_args(a)
    run_merge(a)


if __name__ == "__main__":
    main(sys.argv[1:])
