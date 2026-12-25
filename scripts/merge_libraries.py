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
import gc
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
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
    WRITE_ROW_GROUP,
    atomic_output,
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
from _torch_threads import physical_cores  # noqa: E402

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
_BRACKET_RE = re.compile(r"\[([^\]]*)\]")
_PAIR_MZ_TOL = 1e-3
MEM_FRAG_BATCH = 500_000
SPILL_FRAG_THRESHOLD = 1_000_000
_MOD_DELTA_CACHE: dict[str, int] = {}
_NAME_LUT: dict[tuple[str, int, int], str] = {}


def _default_threads() -> int:
    phys, _ = physical_cores()
    return max(1, int(phys)) if phys else max(1, os.cpu_count() or 4)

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
                del chunk, tbl
                pa.default_memory_pool().release_unused()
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
                del df
                pa.default_memory_pool().release_unused()
        finally:
            pf.close()
    else:
        hdr = pd.read_csv(report_path, sep="\t", nrows=0)
        seq_c, chg_c, qv_c = resolve_cols(set(hdr.columns))
        for chunk in pd.read_csv(report_path, sep="\t", usecols=[seq_c, chg_c, qv_c], chunksize=250_000):
            ingest_df(chunk, seq_c, chg_c, qv_c)
            del chunk

    keys = {k for k, q in min_q.items() if q <= max_q}
    log(f"emp-report: {len(keys)} distinct (peptidoform, charge) entries pass {q_candidates} <= {max_q}")
    return keys


def _mod_delta_1e4(name: str) -> int:
    v = _MOD_DELTA_CACHE.get(name)
    if v is None:
        v = round(mrd.mod_mass(name) * 1e4)
        _MOD_DELTA_CACHE[name] = v
    return v


def mod_composition(peptidoform: str) -> tuple[int, ...]:
    """Sorted modification mass deltas in 1e-4 Da (matching `localise::hypotheses::composition_key`)."""
    s = str(peptidoform)
    if "[" not in s:
        return ()
    mods = _BRACKET_RE.findall(strip_decoy(s))
    if not mods:
        return ()
    if len(mods) == 1:
        return (_mod_delta_1e4(mods[0]),)
    return tuple(sorted(_mod_delta_1e4(m) for m in mods))


def _compute_comp_ids(pf_series: pd.Series) -> np.ndarray:
    """Assign dense int32 composition IDs to `pf_series` (`()` -> 0), parsing modified forms once."""
    out = np.zeros(len(pf_series), dtype=np.int32)
    if len(pf_series) == 0:
        return out
    has_mod = pf_series.astype(str).str.contains("[", regex=False, na=False).to_numpy()
    mod_pos = np.flatnonzero(has_mod)
    if mod_pos.size == 0:
        return out
    codes, uniq = pd.factorize(pf_series.iloc[mod_pos].astype(str), sort=False)
    comp_to_id: dict[tuple[int, ...], int] = {(): 0}
    uniq_ids = np.empty(len(uniq), dtype=np.int32)
    for i, pf in enumerate(uniq.tolist()):
        comp = mod_composition(pf)
        cid = comp_to_id.get(comp)
        if cid is None:
            cid = len(comp_to_id)
            comp_to_id[comp] = cid
        uniq_ids[i] = cid
    out[mod_pos] = uniq_ids[codes]
    return out


def _strip_series(pf_series: pd.Series) -> np.ndarray:
    """Return numpy object array of stripped sequences, fast-pathing unmodified rows."""
    n = len(pf_series)
    if n == 0:
        return np.empty(0, dtype=object)
    s_col = pf_series.astype(str)
    has_mod = s_col.str.contains("[", regex=False, na=False).to_numpy()
    out = s_col.str.removeprefix("DECOY_").to_numpy(dtype=object)
    mod_pos = np.flatnonzero(has_mod)
    if mod_pos.size:
        codes, uniq = pd.factorize(s_col.iloc[mod_pos], sort=False)
        uniq_stripped = np.array([stripped(pf) for pf in uniq.tolist()], dtype=object)
        out = out.copy()
        out[mod_pos] = uniq_stripped[codes]
    return out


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Pair targets and decoys in ANY MuMDIA predicted library without copying DataFrames.

    Supports:
    - Target-only predicted libraries (no decoys).
    - Imported DIA-NN libraries where targets and decoys share `(peptidoform_id, charge)`.
    - FASTA-built libraries (`mumdia predict-frag`) where decoys have distinct `peptidoform_id`s
      and pair via `(base_peptide_id, charge, mod_composition)` with matching `precursor_mz`.

    Returns `(t_idx, d_idx, pair_decoy_cid, has_decoys)` where `pair_decoy_cid[target_cid]`
    gives the paired decoy's `candidate_id` (`-1` for non-target positions).
    """
    is_t = (pred_prec["label"] == "target").to_numpy()
    is_d = (pred_prec["label"] == "decoy").to_numpy()
    t_idx = np.flatnonzero(is_t)
    d_idx = np.flatnonzero(is_d)
    if len(t_idx) == 0:
        raise SystemExit("predicted library has no target precursors")
    dup = pred_prec.loc[is_t, ["peptidoform", "charge"]].duplicated()
    if dup.any():
        raise SystemExit(
            f"predicted library has {int(dup.sum())} duplicate target (peptidoform, charge) key(s)"
        )
    if len(d_idx) == 0:
        log(f"predicted library: {len(t_idx)} targets, target-only (no decoys)")
        return t_idx, d_idx, np.empty(0, dtype=np.int32), False

    cids = pred_prec["candidate_id"].to_numpy(dtype=np.int64)
    max_cid = int(cids.max())
    cid_dt = np.int32 if max_cid < (1 << 31) else np.int64

    # Strategy 1: direct `(peptidoform_id, charge)` pairing (imported libraries).
    if "peptidoform_id" in pred_prec.columns and len(t_idx) == len(d_idx):
        pfid = pred_prec["peptidoform_id"].to_numpy(dtype=np.int64)
        chg = pred_prec["charge"].to_numpy(dtype=np.int64)
        t_pfid, t_chg = pfid[t_idx], chg[t_idx]
        d_pfid, d_chg = pfid[d_idx], chg[d_idx]
        t_ord = np.lexsort((t_chg, t_pfid))
        d_ord = np.lexsort((d_chg, d_pfid))
        t_pfid_s, t_chg_s = t_pfid[t_ord], t_chg[t_ord]
        d_pfid_s, d_chg_s = d_pfid[d_ord], d_chg[d_ord]
        t_unique = len(t_idx) <= 1 or bool(
            np.all((t_pfid_s[1:] != t_pfid_s[:-1]) | (t_chg_s[1:] != t_chg_s[:-1]))
        )
        if t_unique and np.array_equal(t_pfid_s, d_pfid_s) and np.array_equal(t_chg_s, d_chg_s):
            pair_decoy_cid = np.full(max_cid + 1, -1, dtype=cid_dt)
            pair_decoy_cid[cids[t_idx[t_ord]]] = cids[d_idx[d_ord]].astype(cid_dt)
            log(f"predicted library: {len(t_idx)} target/decoy pairs paired on (peptidoform_id, charge)")
            return t_idx, d_idx, pair_decoy_cid, True

    # Strategy 2: FASTA-built `(base_peptide_id, charge, mod_composition)` pairing (`second_pass::plan_rows`).
    if "base_peptide_id" not in pred_prec.columns:
        raise SystemExit(
            "predicted library decoys do not share (peptidoform_id, charge) and table lacks base_peptide_id"
        )
    comp_ids = _compute_comp_ids(pred_prec["peptidoform"])
    bid = pred_prec["base_peptide_id"].to_numpy(dtype=np.int64)
    chg = pred_prec["charge"].to_numpy(dtype=np.int64)
    mz = pred_prec["precursor_mz"].to_numpy(dtype=np.float64)
    t_ord = np.lexsort((cids[t_idx], mz[t_idx], comp_ids[t_idx], chg[t_idx], bid[t_idx]))
    d_ord = np.lexsort((cids[d_idx], mz[d_idx], comp_ids[d_idx], chg[d_idx], bid[d_idx]))
    t_s = t_idx[t_ord]
    d_s = d_idx[d_ord]

    if (
        len(t_s) == len(d_s)
        and np.array_equal(bid[t_s], bid[d_s])
        and np.array_equal(chg[t_s], chg[d_s])
        and np.array_equal(comp_ids[t_s], comp_ids[d_s])
    ):
        off_mass = int((np.abs(mz[t_s] - mz[d_s]) > _PAIR_MZ_TOL).sum())
        if off_mass == 0:
            pair_decoy_cid = np.full(max_cid + 1, -1, dtype=cid_dt)
            pair_decoy_cid[cids[t_s]] = cids[d_s].astype(cid_dt)
            log(
                f"predicted library: {len(t_idx)} target/decoy pairs paired on "
                "(base_peptide_id, charge, mod_composition)"
            )
            return t_idx, d_idx, pair_decoy_cid, True

    # Two-pointer diagnostic walk computing exact unpaired and off-mass pair counts.
    unpaired = 0
    off_mass = 0
    ti = di = 0
    nt, nd = len(t_s), len(d_s)
    while ti < nt or di < nd:
        if di >= nd:
            kt = (int(bid[t_s[ti]]), int(chg[t_s[ti]]), int(comp_ids[t_s[ti]]))
            ti_end = ti + 1
            while ti_end < nt and (int(bid[t_s[ti_end]]), int(chg[t_s[ti_end]]), int(comp_ids[t_s[ti_end]])) == kt:
                ti_end += 1
            unpaired += ti_end - ti
            ti = ti_end
        elif ti >= nt:
            kd = (int(bid[d_s[di]]), int(chg[d_s[di]]), int(comp_ids[d_s[di]]))
            di_end = di + 1
            while di_end < nd and (int(bid[d_s[di_end]]), int(chg[d_s[di_end]]), int(comp_ids[d_s[di_end]])) == kd:
                di_end += 1
            unpaired += di_end - di
            di = di_end
        else:
            kt = (int(bid[t_s[ti]]), int(chg[t_s[ti]]), int(comp_ids[t_s[ti]]))
            kd = (int(bid[d_s[di]]), int(chg[d_s[di]]), int(comp_ids[d_s[di]]))
            if kt < kd:
                ti_end = ti + 1
                while ti_end < nt and (int(bid[t_s[ti_end]]), int(chg[t_s[ti_end]]), int(comp_ids[t_s[ti_end]])) == kt:
                    ti_end += 1
                unpaired += ti_end - ti
                ti = ti_end
            elif kd < kt:
                di_end = di + 1
                while di_end < nd and (int(bid[d_s[di_end]]), int(chg[d_s[di_end]]), int(comp_ids[d_s[di_end]])) == kd:
                    di_end += 1
                unpaired += di_end - di
                di = di_end
            else:
                ti_end = ti + 1
                while ti_end < nt and (int(bid[t_s[ti_end]]), int(chg[t_s[ti_end]]), int(comp_ids[t_s[ti_end]])) == kt:
                    ti_end += 1
                di_end = di + 1
                while di_end < nd and (int(bid[d_s[di_end]]), int(chg[d_s[di_end]]), int(comp_ids[d_s[di_end]])) == kd:
                    di_end += 1
                lt, ld = ti_end - ti, di_end - di
                unpaired += abs(lt - ld)
                n = min(lt, ld)
                if n > 0:
                    off_mass += int((np.abs(mz[t_s[ti:ti + n]] - mz[d_s[di:di + n]]) > _PAIR_MZ_TOL).sum())
                ti, di = ti_end, di_end
    raise SystemExit(
        f"predicted library FASTA pairing failed: {unpaired} unpaired row(s), "
        f"{off_mass} pair(s) with |delta precursor_mz| > {_PAIR_MZ_TOL}"
    )


def _frag_name(ion_str: str, ordinal: int, fc: int) -> str:
    k = (ion_str, ordinal, fc)
    s = _NAME_LUT.get(k)
    if s is None:
        s = f"{ion_str}{ordinal}^{fc}" if fc > 1 else f"{ion_str}{ordinal}"
        _NAME_LUT[k] = s
    return s


def _ion_vocab_rank(vocab: tuple[str, ...]) -> np.ndarray:
    """Return int rank array matching lexicographic sort order of `vocab` strings."""
    order = sorted(range(len(vocab)), key=lambda i: vocab[i])
    rank = np.empty(len(vocab), dtype=np.int32)
    for r, idx in enumerate(order):
        rank[idx] = r
    return rank


def _encode_ion_array(raw_ion, vocab: list[str], lowercase: bool = False) -> np.ndarray:
    """Encode an Arrow/NumPy ion_type column into `uint8` codes using shared `vocab`."""
    codes, uniq = pd.factorize(pd.Series(raw_ion).astype(str), sort=False)
    vmap = {s: i for i, s in enumerate(vocab)}
    remap = np.empty(len(uniq), dtype=np.uint8)
    for i, s in enumerate(uniq.tolist()):
        key = s.lower() if lowercase else s
        code = vmap.get(key)
        if code is None:
            code = len(vocab)
            vocab.append(key)
            vmap[key] = code
        remap[i] = code
    return remap[codes]


class FragmentCSR:
    """Compact flat CSR container of fragments indexed by sorted unique `candidate_id`."""

    __slots__ = (
        "cids",
        "offsets",
        "mz",
        "intensity",
        "ion_type",
        "ordinal",
        "frag_charge",
        "ion_vocab",
    )

    def __init__(
        self,
        cids: np.ndarray,
        offsets: np.ndarray,
        mz: np.ndarray,
        intensity: np.ndarray,
        ion_type: np.ndarray,
        ordinal: np.ndarray,
        frag_charge: np.ndarray,
        ion_vocab: tuple[str, ...] = ("b", "y"),
    ) -> None:
        self.cids = cids
        self.offsets = offsets
        self.mz = mz
        self.intensity = intensity
        self.ion_type = ion_type
        self.ordinal = ordinal
        self.frag_charge = frag_charge
        self.ion_vocab = ion_vocab

    @classmethod
    def empty(cls) -> FragmentCSR:
        return cls(
            np.empty(0, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.int16),
            np.empty(0, dtype=np.uint8),
            ("b", "y"),
        )

    def __len__(self) -> int:
        return int(self.cids.size)

    def num_fragments(self) -> int:
        return int(self.mz.size)

    def find(self, cid: int) -> tuple[int, int] | None:
        if self.cids.size == 0:
            return None
        pos = int(np.searchsorted(self.cids, cid))
        if pos < self.cids.size and int(self.cids[pos]) == int(cid):
            return int(self.offsets[pos]), int(self.offsets[pos + 1])
        return None

    def __contains__(self, cid: int) -> bool:
        return self.find(cid) is not None

    def count_of(self, cid: int) -> int:
        span = self.find(cid)
        return 0 if span is None else span[1] - span[0]

    def charge_counts(self, cid: int) -> tuple[int, int]:
        span = self.find(cid)
        if span is None:
            return 0, 0
        fc = self.frag_charge[span[0]:span[1]]
        return int((fc == 1).sum()), int((fc == 2).sum())

    def to_dataframe(self, cid: int) -> pd.DataFrame:
        span = self.find(cid)
        if span is None:
            return pd.DataFrame(
                columns=["mz", "predicted_intensity", "name", "ion_type", "ordinal", "frag_charge"]
            )
        a, b = span
        vocab = self.ion_vocab
        ions = [vocab[int(i)] for i in self.ion_type[a:b].tolist()]
        ords = self.ordinal[a:b].astype(np.int32)
        fcs = self.frag_charge[a:b].astype(np.int32)
        names = [_frag_name(it, int(o), int(z)) for it, o, z in zip(ions, ords.tolist(), fcs.tolist())]
        return pd.DataFrame(
            {
                "mz": self.mz[a:b].copy(),
                "predicted_intensity": self.intensity[a:b].copy(),
                "name": names,
                "ion_type": ions,
                "ordinal": ords,
                "frag_charge": fcs,
            }
        )

    @classmethod
    def from_df_dict(cls, d: dict[int, pd.DataFrame]) -> FragmentCSR:
        if not d:
            return cls.empty()
        builder = FragmentCSRBuilder()
        vocab = builder.ion_vocab
        for cid in sorted(d):
            df = d[cid]
            if df is None or df.empty:
                continue
            ions = _encode_ion_array(df["ion_type"], vocab, lowercase=True)
            builder.append_slice(
                int(cid),
                df["mz"].to_numpy(dtype=np.float64),
                df["predicted_intensity"].to_numpy(dtype=np.float32),
                ions,
                df["ordinal"].to_numpy(dtype=np.int16),
                df["frag_charge"].to_numpy(dtype=np.uint8),
                vocab,
            )
        return builder.build()


class FragmentCSRBuilder:
    """Chunked builder accumulating fragment slices into flat arrays and finalizing `FragmentCSR`."""

    def __init__(self) -> None:
        self._cids: list[np.ndarray] = []
        self._mz: list[np.ndarray] = []
        self._int: list[np.ndarray] = []
        self._ion: list[np.ndarray] = []
        self._ord: list[np.ndarray] = []
        self._fc: list[np.ndarray] = []
        self.ion_vocab: list[str] = ["b", "y"]

    def append_slice(
        self,
        dst_cid: int,
        mz: np.ndarray,
        inten: np.ndarray,
        ion: np.ndarray,
        ord_: np.ndarray,
        fc: np.ndarray,
        src_vocab=None,
    ) -> None:
        n = len(mz)
        if n == 0:
            return
        if src_vocab is not None and list(src_vocab) != self.ion_vocab:
            vmap = {s: i for i, s in enumerate(self.ion_vocab)}
            remap = np.empty(len(src_vocab), dtype=np.uint8)
            for i, s in enumerate(src_vocab):
                code = vmap.get(s)
                if code is None:
                    code = len(self.ion_vocab)
                    self.ion_vocab.append(s)
                    vmap[s] = code
                remap[i] = code
            ion_arr = remap[np.asarray(ion, dtype=np.uint8)]
        else:
            ion_arr = np.asarray(ion, dtype=np.uint8)
        self._cids.append(np.full(n, int(dst_cid), dtype=np.int64))
        self._mz.append(np.asarray(mz, dtype=np.float64))
        self._int.append(np.asarray(inten, dtype=np.float32))
        self._ion.append(ion_arr)
        self._ord.append(np.asarray(ord_, dtype=np.int16))
        self._fc.append(np.asarray(fc, dtype=np.uint8))

    def num_fragments(self) -> int:
        return sum(len(a) for a in self._mz)

    def append_csr(self, csr: FragmentCSR) -> None:
        if csr.mz.size == 0:
            return
        counts = np.diff(csr.offsets)
        cids = np.repeat(csr.cids.astype(np.int64, copy=False), counts)
        src_vocab = list(csr.ion_vocab)
        if src_vocab != self.ion_vocab:
            vmap = {s: i for i, s in enumerate(self.ion_vocab)}
            remap = np.empty(len(src_vocab), dtype=np.uint8)
            for i, s in enumerate(src_vocab):
                code = vmap.get(s)
                if code is None:
                    code = len(self.ion_vocab)
                    self.ion_vocab.append(s)
                    vmap[s] = code
                remap[i] = code
            ion_arr = remap[csr.ion_type]
        else:
            ion_arr = csr.ion_type
        self._cids.append(cids)
        self._mz.append(csr.mz)
        self._int.append(csr.intensity)
        self._ion.append(ion_arr)
        self._ord.append(csr.ordinal)
        self._fc.append(csr.frag_charge)

    def build(self) -> FragmentCSR:
        if not self._cids:
            return FragmentCSR.empty()
        cids = np.concatenate(self._cids)
        mz = np.concatenate(self._mz)
        inten = np.concatenate(self._int)
        ion = np.concatenate(self._ion)
        ord_ = np.concatenate(self._ord)
        fc = np.concatenate(self._fc)
        self._cids.clear()
        self._mz.clear()
        self._int.clear()
        self._ion.clear()
        self._ord.clear()
        self._fc.clear()
        if cids.size > 1 and not bool(np.all(cids[1:] >= cids[:-1])):
            order = np.argsort(cids, kind="mergesort")
            cids = cids[order]
            mz = mz[order]
            inten = inten[order]
            ion = ion[order]
            ord_ = ord_[order]
            fc = fc[order]
        bounds = np.flatnonzero(np.r_[True, cids[1:] != cids[:-1], True])
        return FragmentCSR(
            cids[bounds[:-1]].copy(),
            bounds,
            mz,
            inten,
            ion,
            ord_,
            fc,
            tuple(self.ion_vocab),
        )


def _csr_from_sorted_arrays(
    cids: np.ndarray,
    mz: np.ndarray,
    inten: np.ndarray,
    ion: np.ndarray,
    ord_: np.ndarray,
    fc: np.ndarray,
    ion_vocab: tuple[str, ...] = ("b", "y"),
) -> FragmentCSR:
    if cids.size == 0:
        return FragmentCSR.empty()
    bounds = np.flatnonzero(np.r_[True, cids[1:] != cids[:-1], True])
    return FragmentCSR(
        cids[bounds[:-1]].copy(),
        bounds,
        mz,
        inten,
        ion,
        ord_,
        fc,
        ion_vocab,
    )


def _spill_csr(csr: FragmentCSR, prefix: str) -> tuple[str, str]:
    """Write a `FragmentCSR` to two snappy parquet files (zero pickle) for temporary shedding."""
    idx_path = f"{prefix}.idx.parquet"
    frags_path = f"{prefix}.frags.parquet"
    lengths = np.diff(csr.offsets).astype(np.int64, copy=False) if csr.offsets.size > 1 else np.empty(0, dtype=np.int64)
    idx_tbl = pa.table(
        {
            "cids": pa.array(csr.cids.astype(np.int64, copy=False), pa.int64()),
            "lengths": pa.array(lengths, pa.int64()),
        }
    )
    pq.write_table(idx_tbl, idx_path, compression="snappy")
    del idx_tbl
    meta = {b"mumdia.ion_vocab": json.dumps(list(csr.ion_vocab)).encode("utf-8")}
    frag_schema = pa.schema(
        [
            pa.field("mz", pa.float64(), False),
            pa.field("intensity", pa.float32(), False),
            pa.field("ion_type", pa.uint8(), False),
            pa.field("ordinal", pa.int16(), False),
            pa.field("frag_charge", pa.uint8(), False),
        ],
        metadata=meta,
    )
    frag_tbl = pa.table(
        {
            "mz": pa.array(csr.mz, pa.float64()),
            "intensity": pa.array(csr.intensity, pa.float32()),
            "ion_type": pa.array(csr.ion_type, pa.uint8()),
            "ordinal": pa.array(csr.ordinal, pa.int16()),
            "frag_charge": pa.array(csr.frag_charge, pa.uint8()),
        },
        schema=frag_schema,
    )
    pq.write_table(frag_tbl, frags_path, compression="snappy")
    del frag_tbl
    pa.default_memory_pool().release_unused()
    return idx_path, frags_path


def _load_csr(idx_path: str, frags_path: str) -> FragmentCSR:
    """Reload a spilled `FragmentCSR` and always remove both backing parquet files."""
    try:
        idx_tbl = read_parquet_table(idx_path)
        cids = idx_tbl.column("cids").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        lengths = idx_tbl.column("lengths").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        del idx_tbl
        offsets = np.empty(len(lengths) + 1, dtype=np.int64)
        offsets[0] = 0
        if len(lengths):
            np.cumsum(lengths, out=offsets[1:])
        frag_tbl = read_parquet_table(frags_path)
        meta = frag_tbl.schema.metadata or {}
        raw_vocab = meta.get(b"mumdia.ion_vocab")
        vocab = tuple(json.loads(raw_vocab.decode("utf-8"))) if raw_vocab else ("b", "y")
        mz = frag_tbl.column("mz").combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        inten = frag_tbl.column("intensity").combine_chunks().to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        ion = frag_tbl.column("ion_type").combine_chunks().to_numpy(zero_copy_only=False).astype(np.uint8, copy=False)
        ord_ = frag_tbl.column("ordinal").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int16, copy=False)
        fc = frag_tbl.column("frag_charge").combine_chunks().to_numpy(zero_copy_only=False).astype(np.uint8, copy=False)
        del frag_tbl
        pa.default_memory_pool().release_unused()
        return FragmentCSR(cids, offsets, mz, inten, ion, ord_, fc, vocab)
    finally:
        for p in (idx_path, frags_path):
            try:
                os.remove(p)
            except OSError:
                pass


def _read_cid_rg_stats(
    pf, cid_idx: int
) -> tuple[bool, bool, list[int | None], list[int | None], list[bool]]:
    """Inspect per-row-group `candidate_id` min/max statistics from a parquet footer."""
    num_rgs = pf.num_row_groups
    rg_mins: list[int | None] = [None] * num_rgs
    rg_maxs: list[int | None] = [None] * num_rgs
    rg_has_rows: list[bool] = [False] * num_rgs
    have_stats = True
    monotonic_rgs = True
    prev_max: int | None = None
    for rg in range(num_rgs):
        rg_meta = pf.metadata.row_group(rg)
        if rg_meta.num_rows == 0:
            continue
        rg_has_rows[rg] = True
        st = rg_meta.column(cid_idx).statistics
        if (
            st is None
            or not st.has_min_max
            or st.min is None
            or st.max is None
            or (st.null_count or 0) != 0
        ):
            have_stats = False
            monotonic_rgs = False
            continue
        try:
            rmin = int(st.min)
            rmax = int(st.max)
        except (TypeError, ValueError):
            have_stats = False
            monotonic_rgs = False
            continue
        if rmin > rmax:
            have_stats = False
            monotonic_rgs = False
            continue
        rg_mins[rg] = rmin
        rg_maxs[rg] = rmax
        if prev_max is not None and rmin < prev_max:
            monotonic_rgs = False
        prev_max = rmax
    return have_stats, monotonic_rgs, rg_mins, rg_maxs, rg_has_rows


def _iter_matching_rgs(pf, cid_idx: int, sorted_cids: np.ndarray, read_cols: list[str]):
    """Yield `(cid_s, rest_tbl)` for rows matching `sorted_cids`, pruning via footer stats and probing sparse RGs."""
    min_cid = int(sorted_cids[0])
    max_cid = int(sorted_cids[-1])
    use_dense = min_cid >= 0 and (max_cid <= 16 * sorted_cids.size or max_cid <= 1_000_000)
    want = None
    if use_dense:
        want = np.zeros(max_cid + 1, dtype=bool)
        want[sorted_cids] = True
    rest_cols = [c for c in read_cols if c != "candidate_id"]

    def _probe_col(cid_col) -> tuple[np.ndarray, np.ndarray]:
        if cid_col.null_count:
            valid_np = pc.is_valid(cid_col).combine_chunks().to_numpy(zero_copy_only=False)
            cid_np = pc.fill_null(
                cid_col.cast(pa.int64(), safe=False), pa.scalar(-1, type=pa.int64())
            ).combine_chunks().to_numpy(zero_copy_only=False)
        else:
            valid_np = None
            cid_np = cid_col.combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        if use_dense:
            inside = (cid_np >= 0) & (cid_np <= max_cid)
            sel = np.zeros(cid_np.size, dtype=bool)
            if inside.any():
                sel[inside] = want[cid_np[inside]]
        else:
            pos = np.searchsorted(sorted_cids, cid_np)
            in_b = pos < sorted_cids.size
            sel = np.zeros(cid_np.size, dtype=bool)
            if in_b.any():
                sel[in_b] = sorted_cids[pos[in_b]] == cid_np[in_b]
        if valid_np is not None:
            sel &= valid_np
        return cid_np, sel

    for rg in range(pf.num_row_groups):
        rg_meta = pf.metadata.row_group(rg)
        if rg_meta.num_rows == 0:
            continue
        st = rg_meta.column(cid_idx).statistics
        if (
            st is not None
            and st.has_min_max
            and st.min is not None
            and st.max is not None
            and (st.null_count or 0) == 0
        ):
            rg_min = int(st.min)
            rg_max = int(st.max)
            if rg_max < min_cid or rg_min > max_cid:
                continue
            lo_pos = int(np.searchsorted(sorted_cids, rg_min, side="left"))
            hi_pos = int(np.searchsorted(sorted_cids, rg_max, side="right"))
            est_hits = hi_pos - lo_pos
            if est_hits == 0:
                continue
            probe_first = est_hits * 10 < rg_meta.num_rows
        else:
            probe_first = True

        if probe_first:
            cid_tbl = pf.read_row_group(rg, columns=["candidate_id"], use_threads=False)
            cid_np, sel = _probe_col(cid_tbl.column(0))
            del cid_tbl
            if not sel.any():
                del cid_np, sel
                pa.default_memory_pool().release_unused()
                continue
            cid_s = cid_np[sel]
            del cid_np
            rest_raw = pf.read_row_group(rg, columns=rest_cols, use_threads=False)
            rest_tbl = rest_raw if sel.all() else rest_raw.filter(pa.array(sel))
            del rest_raw, sel
            yield cid_s, rest_tbl
        else:
            t = pf.read_row_group(rg, columns=read_cols, use_threads=False)
            cid_np, sel = _probe_col(t.column("candidate_id"))
            if not sel.any():
                del t, cid_np, sel
                pa.default_memory_pool().release_unused()
                continue
            cid_s = cid_np[sel]
            del cid_np
            sub = t.select(rest_cols)
            rest_tbl = sub if sel.all() else sub.filter(pa.array(sel))
            del t, sub, sel
            yield cid_s, rest_tbl


def clean_empirical_fragments(
    emp_frag_path: str,
    allowed_cids: np.ndarray,
    mz_min: float = 0.0,
    mz_max: float = 0.0,
    max_frags: int = 0,
    min_frags: int = 0,
    retain_cids: np.ndarray | None = None,
    out_counts: dict[int, int] | None = None,
) -> FragmentCSR:
    """Read, filter, deduplicate, cap, and uniformly max-normalize empirical MS2 fragments into CSR."""
    if len(allowed_cids) == 0:
        return FragmentCSR.empty()
    sorted_cids = np.unique(np.asarray(allowed_cids, dtype=np.int64))
    if sorted_cids.size == 0:
        return FragmentCSR.empty()

    read_cols = ["candidate_id", "mz", "predicted_intensity", "ion_type", "ordinal", "frag_charge"]
    cid_chunks: list[np.ndarray] = []
    mz_chunks: list[np.ndarray] = []
    int_chunks: list[np.ndarray] = []
    ion_chunks: list[np.ndarray] = []
    ord_chunks: list[np.ndarray] = []
    fc_chunks: list[np.ndarray] = []

    pf = pq.ParquetFile(emp_frag_path, pre_buffer=False)
    try:
        cols = list(pf.schema_arrow.names)
        missing = [c for c in _REQ_FRAG if c not in cols]
        if missing:
            raise SystemExit(f"empirical fragments {emp_frag_path}: missing column(s) {missing}")
        cid_idx = cols.index("candidate_id")
        for cid_s, rest_tbl in _iter_matching_rgs(pf, cid_idx, sorted_cids, read_cols):
            ion_col = rest_tbl.column("ion_type")
            if pa.types.is_dictionary(ion_col.type):
                ion_col = ion_col.cast(ion_col.type.value_type)
            if not (pa.types.is_string(ion_col.type) or pa.types.is_large_string(ion_col.type)):
                ion_col = ion_col.cast(pa.string())
            ion_low = pc.ascii_lower(ion_col)
            mz_col = rest_tbl.column("mz")
            if pa.types.is_null(mz_col.type):
                mz_col = mz_col.cast(pa.float64())
            mz_f64 = mz_col if mz_col.type == pa.float64() else pc.cast(mz_col, pa.float64(), safe=False)
            int_col = rest_tbl.column("predicted_intensity")
            if pa.types.is_null(int_col.type):
                int_col = int_col.cast(pa.float64())
            int_f64 = int_col if int_col.type == pa.float64() else pc.cast(int_col, pa.float64(), safe=False)
            fc_col = rest_tbl.column("frag_charge")
            if pa.types.is_null(fc_col.type):
                fc_col = fc_col.cast(pa.int64())
            ord_col = rest_tbl.column("ordinal")

            is_y_pa = pc.equal(ion_low, pa.scalar("y", type=ion_low.type))
            is_b_pa = pc.equal(ion_low, pa.scalar("b", type=ion_low.type))
            keep_pa = pc.or_kleene(is_b_pa, is_y_pa)
            fc_ok = pc.or_kleene(pc.equal(fc_col, 1), pc.equal(fc_col, 2))
            keep_pa = pc.and_kleene(keep_pa, fc_ok)
            keep_pa = pc.and_kleene(keep_pa, pc.is_finite(int_f64))
            keep_pa = pc.and_kleene(keep_pa, pc.greater(int_f64, 0.0))
            keep_pa = pc.and_kleene(keep_pa, pc.is_finite(mz_f64))
            keep_pa = pc.and_kleene(keep_pa, pc.greater(mz_f64, 0.0))
            if mz_min > 0.0:
                keep_pa = pc.and_kleene(keep_pa, pc.greater_equal(mz_f64, float(mz_min)))
            if mz_max > 0.0:
                keep_pa = pc.and_kleene(keep_pa, pc.less_equal(mz_f64, float(mz_max)))
            keep_pa = pc.and_kleene(keep_pa, pc.is_valid(ord_col))
            if pa.types.is_floating(ord_col.type):
                keep_pa = pc.and_kleene(keep_pa, pc.is_finite(ord_col))
            keep_pa = pc.fill_null(keep_pa, pa.scalar(False, type=pa.bool_()))

            keep_np = keep_pa.combine_chunks().to_numpy(zero_copy_only=False)
            if keep_np.any():
                cid_chunks.append(cid_s[keep_np])
                mz_chunks.append(
                    mz_f64.filter(keep_pa).combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                )
                int_chunks.append(
                    int_f64.filter(keep_pa).combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                )
                ion_chunks.append(
                    is_y_pa.filter(keep_pa).combine_chunks().to_numpy(zero_copy_only=False).astype(np.uint8, copy=False)
                )
                ord_chunks.append(
                    ord_col.filter(keep_pa).combine_chunks().to_numpy(zero_copy_only=False).astype(np.int16, copy=False)
                )
                fc_chunks.append(
                    fc_col.filter(keep_pa).combine_chunks().to_numpy(zero_copy_only=False).astype(np.uint8, copy=False)
                )
            del cid_s, rest_tbl, ion_col, ion_low, mz_col, mz_f64, int_col, int_f64, fc_col, ord_col
            del is_y_pa, is_b_pa, fc_ok, keep_pa, keep_np
            pa.default_memory_pool().release_unused()
    finally:
        pf.close()

    if not cid_chunks:
        return FragmentCSR.empty()

    cids = np.concatenate(cid_chunks)
    mzs = np.concatenate(mz_chunks)
    intens_f64 = np.concatenate(int_chunks)
    ions_u8 = np.concatenate(ion_chunks)
    ords_i16 = np.concatenate(ord_chunks)
    fcs_u8 = np.concatenate(fc_chunks)
    del cid_chunks, mz_chunks, int_chunks, ion_chunks, ord_chunks, fc_chunks

    # Primary sort: candidate_id ASC, intensity DESC, ion ASC (b=0 < y=1), ordinal ASC, charge ASC.
    ord_int = np.lexsort((fcs_u8, ords_i16, ions_u8, -intens_f64, cids))
    cids = cids[ord_int]
    mzs = mzs[ord_int]
    intens_f64 = intens_f64[ord_int]
    ions_u8 = ions_u8[ord_int]
    ords_i16 = ords_i16[ord_int]
    fcs_u8 = fcs_u8[ord_int]
    del ord_int

    # Deduplicate (candidate_id, ion_type, ordinal, frag_charge) keeping FIRST (highest intensity).
    key_ord = np.lexsort((fcs_u8, ords_i16, ions_u8, cids))
    dup_in_ord = np.zeros(len(cids), dtype=bool)
    if len(cids) > 1:
        dup_in_ord[1:] = (
            (cids[key_ord[1:]] == cids[key_ord[:-1]])
            & (ions_u8[key_ord[1:]] == ions_u8[key_ord[:-1]])
            & (ords_i16[key_ord[1:]] == ords_i16[key_ord[:-1]])
            & (fcs_u8[key_ord[1:]] == fcs_u8[key_ord[:-1]])
        )
    if dup_in_ord.any():
        keep_dedup = np.ones(len(cids), dtype=bool)
        keep_dedup[key_ord[dup_in_ord]] = False
        cids = cids[keep_dedup]
        mzs = mzs[keep_dedup]
        intens_f64 = intens_f64[keep_dedup]
        ions_u8 = ions_u8[keep_dedup]
        ords_i16 = ords_i16[keep_dedup]
        fcs_u8 = fcs_u8[keep_dedup]
        del keep_dedup
    del key_ord, dup_in_ord

    if max_frags > 0 and len(cids) > 0:
        is_start = np.empty(len(cids), dtype=bool)
        is_start[0] = True
        is_start[1:] = cids[1:] != cids[:-1]
        starts = np.flatnonzero(is_start)
        grp_start = np.repeat(starts, np.diff(np.append(starts, len(cids))))
        keep_rk = (np.arange(len(cids)) - grp_start) < max_frags
        if not keep_rk.all():
            cids = cids[keep_rk]
            mzs = mzs[keep_rk]
            intens_f64 = intens_f64[keep_rk]
            ions_u8 = ions_u8[keep_rk]
            ords_i16 = ords_i16[keep_rk]
            fcs_u8 = fcs_u8[keep_rk]
        del is_start, starts, grp_start, keep_rk

    bounds = np.flatnonzero(np.r_[True, cids[1:] != cids[:-1], True])
    uniq_cids = cids[bounds[:-1]]
    cnts = np.diff(bounds)
    if out_counts is not None:
        for c, n in zip(uniq_cids.tolist(), cnts.tolist()):
            out_counts[c] = n

    if min_frags > 0 or retain_cids is not None:
        grp_keep = np.ones(len(uniq_cids), dtype=bool)
        if min_frags > 0:
            grp_keep &= cnts >= min_frags
        if retain_cids is not None:
            if len(retain_cids) == 0:
                grp_keep[:] = False
            else:
                r_sorted = np.sort(retain_cids.astype(np.int64))
                pos = np.searchsorted(r_sorted, uniq_cids)
                in_r = pos < len(r_sorted)
                hit_r = np.zeros(len(uniq_cids), dtype=bool)
                if in_r.any():
                    hit_r[in_r] = r_sorted[pos[in_r]] == uniq_cids[in_r]
                grp_keep &= hit_r
        if not grp_keep.any():
            return FragmentCSR.empty()
        if not grp_keep.all():
            row_keep = np.repeat(grp_keep, cnts)
            cids = cids[row_keep]
            mzs = mzs[row_keep]
            intens_f64 = intens_f64[row_keep]
            ions_u8 = ions_u8[row_keep]
            ords_i16 = ords_i16[row_keep]
            fcs_u8 = fcs_u8[row_keep]
            bounds = np.flatnonzero(np.r_[True, cids[1:] != cids[:-1], True])
            uniq_cids = cids[bounds[:-1]]
            cnts = np.diff(bounds)
            del row_keep
        del grp_keep

    # Uniform max-normalization across z1 and z2 together per precursor (first row is max).
    mx_per_row = np.repeat(intens_f64[bounds[:-1]], cnts)
    intens_f32 = (intens_f64 / mx_per_row).astype(np.float32)
    del intens_f64, mx_per_row, bounds, uniq_cids, cnts

    fin = np.lexsort((fcs_u8, ords_i16, ions_u8, cids))
    return _csr_from_sorted_arrays(
        cids[fin], mzs[fin], intens_f32[fin], ions_u8[fin], ords_i16[fin], fcs_u8[fin], ("b", "y")
    )


def collect_pred_fragments_for(pred_frag_path: str, cids: set[int]) -> FragmentCSR:
    """Read predicted fragments only for the requested `candidate_id`s into a compact CSR."""
    if cids is None or len(cids) == 0:
        return FragmentCSR.empty()
    cid_arr = np.fromiter(cids, dtype=np.int64) if isinstance(cids, set) else np.asarray(cids, dtype=np.int64)
    if cid_arr.size == 0:
        return FragmentCSR.empty()
    sorted_cids = np.unique(cid_arr)

    read_cols = ["candidate_id", "mz", "predicted_intensity", "ion_type", "ordinal", "frag_charge"]
    cid_chunks: list[np.ndarray] = []
    mz_chunks: list[np.ndarray] = []
    int_chunks: list[np.ndarray] = []
    ion_chunks: list[np.ndarray] = []
    ord_chunks: list[np.ndarray] = []
    fc_chunks: list[np.ndarray] = []
    ion_vocab: list[str] = ["b", "y"]

    pf = pq.ParquetFile(pred_frag_path, pre_buffer=False)
    try:
        cols = list(pf.schema_arrow.names)
        missing = [c for c in _REQ_FRAG if c not in cols]
        if missing:
            raise SystemExit(f"predicted fragments {pred_frag_path}: missing column(s) {missing}")
        cid_idx = cols.index("candidate_id")
        for cid_s, rest_tbl in _iter_matching_rgs(pf, cid_idx, sorted_cids, read_cols):
            cid_chunks.append(cid_s)
            mz_chunks.append(rest_tbl.column("mz").combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64, copy=False))
            int_chunks.append(
                rest_tbl.column("predicted_intensity")
                .combine_chunks()
                .to_numpy(zero_copy_only=False)
                .astype(np.float32, copy=False)
            )
            ion_raw = rest_tbl.column("ion_type").combine_chunks().to_numpy(zero_copy_only=False)
            ion_chunks.append(_encode_ion_array(ion_raw, ion_vocab, lowercase=False))
            ord_chunks.append(rest_tbl.column("ordinal").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int16, copy=False))
            fc_chunks.append(rest_tbl.column("frag_charge").combine_chunks().to_numpy(zero_copy_only=False).astype(np.uint8, copy=False))
            del rest_tbl, ion_raw
            pa.default_memory_pool().release_unused()
    finally:
        pf.close()

    if not cid_chunks:
        return FragmentCSR.empty()
    all_cids = np.concatenate(cid_chunks)
    all_mzs = np.concatenate(mz_chunks)
    all_ints = np.concatenate(int_chunks)
    all_ions = np.concatenate(ion_chunks)
    all_ords = np.concatenate(ord_chunks)
    all_fcs = np.concatenate(fc_chunks)
    del cid_chunks, mz_chunks, int_chunks, ion_chunks, ord_chunks, fc_chunks
    if all_cids.size > 1 and not bool(np.all(all_cids[1:] >= all_cids[:-1])):
        order = np.argsort(all_cids, kind="mergesort")
        all_cids = all_cids[order]
        all_mzs = all_mzs[order]
        all_ints = all_ints[order]
        all_ions = all_ions[order]
        all_ords = all_ords[order]
        all_fcs = all_fcs[order]
    return _csr_from_sorted_arrays(
        all_cids, all_mzs, all_ints, all_ions, all_ords, all_fcs, tuple(ion_vocab)
    )


def _build_cosine_keys(csr: FragmentCSR, vocab_map: dict[str, int]) -> np.ndarray | None:
    """Pack `(ion_lower_id, ordinal, frag_charge)` into `int64` keys, or `None` if out of range."""
    if csr.ordinal.size == 0:
        return np.empty(0, dtype=np.int64)
    if int(csr.ordinal.min()) < 0 or int(csr.ordinal.max()) >= (1 << 20):
        return None
    if int(csr.frag_charge.min()) < 0 or int(csr.frag_charge.max()) >= 16:
        return None
    lut = np.empty(len(csr.ion_vocab), dtype=np.int64)
    for i, s in enumerate(csr.ion_vocab):
        low = s.lower()
        code = vocab_map.get(low)
        if code is None:
            code = len(vocab_map)
            vocab_map[low] = code
        lut[i] = code
    return (
        (lut[csr.ion_type] << 24)
        | (csr.ordinal.astype(np.int64) << 4)
        | csr.frag_charge.astype(np.int64)
    )


def _slice_cosine_keys(
    csr: FragmentCSR, a: int, b: int, vocab_map: dict[str, int]
) -> np.ndarray | None:
    if a >= b:
        return np.empty(0, dtype=np.int64)
    ords = csr.ordinal[a:b]
    fcs = csr.frag_charge[a:b]
    if int(ords.min()) < 0 or int(ords.max()) >= (1 << 20):
        return None
    if int(fcs.min()) < 0 or int(fcs.max()) >= 16:
        return None
    lut = np.empty(len(csr.ion_vocab), dtype=np.int64)
    for i, s in enumerate(csr.ion_vocab):
        low = s.lower()
        code = vocab_map.get(low)
        if code is None:
            code = len(vocab_map)
            vocab_map[low] = code
        lut[i] = code
    return (lut[csr.ion_type[a:b]] << 24) | (ords.astype(np.int64) << 4) | fcs.astype(np.int64)


def _clean_key_slice(k: np.ndarray, v_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = v_raw.astype(np.float64, copy=False)
    keep = np.isfinite(v) & (v > 0.0)
    if not keep.all():
        k = k[keep]
        v = v[keep]
    if k.size > 1 and not bool(np.all(k[1:] > k[:-1])):
        order = np.argsort(k, kind="stable")
        k = k[order]
        v = v[order]
        is_last = np.empty(k.size, dtype=bool)
        is_last[:-1] = k[:-1] != k[1:]
        is_last[-1] = True
        if not is_last.all():
            k = k[is_last]
            v = v[is_last]
    return k, v


def _cosine_from_key_slices(
    ek: np.ndarray, ev_raw: np.ndarray, pk: np.ndarray, pv_raw: np.ndarray
) -> float:
    ek, ev = _clean_key_slice(ek, ev_raw)
    if ek.size == 0:
        return 0.0
    pk, pv = _clean_key_slice(pk, pv_raw)
    if pk.size == 0:
        return 0.0
    ne = float(np.sqrt(np.dot(ev, ev)))
    np_ = float(np.sqrt(np.dot(pv, pv)))
    if ne <= 0.0 or np_ <= 0.0:
        return 0.0
    pos = np.searchsorted(pk, ek)
    in_b = pos < pk.size
    if not in_b.any():
        return 0.0
    ek_b = ek[in_b]
    pos_b = pos[in_b]
    match = pk[pos_b] == ek_b
    if not match.any():
        return 0.0
    dot = float(np.dot(ev[in_b][match], pv[pos_b[match]]))
    return float(min(1.0, max(0.0, dot / (ne * np_))))


def _fragment_cosine_csr_dict(
    emp_csr: FragmentCSR, es: tuple[int, int], pred_csr: FragmentCSR, ps: tuple[int, int]
) -> float:
    ea, eb = es
    pa_, pb_ = ps
    e_vocab = emp_csr.ion_vocab
    p_vocab = pred_csr.ion_vocab
    e_map = {
        (e_vocab[int(it)].lower(), int(o), int(z)): float(v)
        for it, o, z, v in zip(
            emp_csr.ion_type[ea:eb].tolist(),
            emp_csr.ordinal[ea:eb].tolist(),
            emp_csr.frag_charge[ea:eb].tolist(),
            emp_csr.intensity[ea:eb].tolist(),
        )
        if np.isfinite(v) and v > 0.0
    }
    p_map = {
        (p_vocab[int(it)].lower(), int(o), int(z)): float(v)
        for it, o, z, v in zip(
            pred_csr.ion_type[pa_:pb_].tolist(),
            pred_csr.ordinal[pa_:pb_].tolist(),
            pred_csr.frag_charge[pa_:pb_].tolist(),
            pred_csr.intensity[pa_:pb_].tolist(),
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


def fragment_cosine_csr(
    emp_csr: FragmentCSR, emp_cid: int, pred_csr: FragmentCSR, pred_cid: int
) -> float:
    """Cosine similarity between empirical and predicted fragments directly from CSR arrays."""
    es = emp_csr.find(emp_cid)
    ps = pred_csr.find(pred_cid)
    if es is None or ps is None:
        return 0.0
    vocab_map: dict[str, int] = {"b": 0, "y": 1}
    ek = _slice_cosine_keys(emp_csr, es[0], es[1], vocab_map)
    pk = _slice_cosine_keys(pred_csr, ps[0], ps[1], vocab_map)
    if ek is None or pk is None:
        return _fragment_cosine_csr_dict(emp_csr, es, pred_csr, ps)
    return _cosine_from_key_slices(
        ek, emp_csr.intensity[es[0]:es[1]], pk, pred_csr.intensity[ps[0]:ps[1]]
    )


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


def trim_decoy_fragments_csr(
    src_csr: FragmentCSR,
    dcid: int,
    target_z1: int,
    target_z2: int,
    *,
    ion_rank: np.ndarray | None = None,
    span: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Trim a decoy's CSR fragments to match target `(z1, z2)` counts, then max-normalize."""
    if span is None:
        span = src_csr.find(dcid)
        if span is None:
            return None
    a, b = span
    inten = src_csr.intensity[a:b].astype(np.float64)
    keep = np.isfinite(inten) & (inten > 0.0)
    if not keep.any():
        return None
    mz = src_csr.mz[a:b]
    ion = src_csr.ion_type[a:b]
    ord_ = src_csr.ordinal[a:b]
    fc = src_csr.frag_charge[a:b]
    if not keep.all():
        mz = mz[keep]
        inten = inten[keep]
        ion = ion[keep]
        ord_ = ord_[keep]
        fc = fc[keep]

    if src_csr.ion_vocab == ("b", "y"):
        ion_sort = ion
    else:
        rank = _ion_vocab_rank(src_csr.ion_vocab) if ion_rank is None else ion_rank
        ion_sort = rank[ion]
    desc = np.lexsort((fc, ord_, ion_sort, -inten))
    target_total = int(target_z1) + int(target_z2)
    if desc.size > target_total > 0:
        fc_desc = fc[desc]
        idx_z1 = np.flatnonzero(fc_desc == 1)[:target_z1]
        idx_z2 = np.flatnonzero(fc_desc == 2)[:target_z2]
        picked = np.concatenate([idx_z1, idx_z2])
        if picked.size < target_total:
            mask = np.ones(desc.size, dtype=bool)
            mask[picked] = False
            rest = np.flatnonzero(mask)[: target_total - picked.size]
            picked = np.concatenate([picked, rest])
        picked.sort()
        sel = desc[picked]
    else:
        sel = desc

    mz = mz[sel]
    inten = inten[sel]
    ion = ion[sel]
    ord_ = ord_[sel]
    fc = fc[sel]
    ion_sort = ion_sort[sel]

    mx = float(inten.max())
    inten_f32 = (inten / mx).astype(np.float32) if mx > 0.0 else inten.astype(np.float32)
    fin = np.lexsort((fc, ord_, ion_sort))
    return mz[fin], inten_f32[fin], ion[fin], ord_[fin], fc[fin]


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


def _read_worker_intensities(out_pq: str) -> FragmentCSR:
    """Read `(id, ion_type, ordinal, frag_charge, intensity)` output of peptdeep/ms2pip workers into CSR."""
    t = read_parquet_table(out_pq)
    if t.num_rows == 0:
        return FragmentCSR.empty()
    ids = t.column("id").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64)
    ion_vocab: list[str] = ["b", "y"]
    ion_raw = t.column("ion_type").combine_chunks().to_numpy(zero_copy_only=False)
    ions = _encode_ion_array(ion_raw, ion_vocab, lowercase=True)
    ords = t.column("ordinal").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int16)
    fcs = t.column("frag_charge").combine_chunks().to_numpy(zero_copy_only=False).astype(np.uint8)
    intens = t.column("intensity").combine_chunks().to_numpy(zero_copy_only=False).astype(np.float32)
    del t, ion_raw
    pa.default_memory_pool().release_unused()
    if ids.size > 1 and not bool(np.all(ids[1:] >= ids[:-1])):
        order = np.argsort(ids, kind="mergesort")
        ids, ions, ords, fcs, intens = ids[order], ions[order], ords[order], fcs[order], intens[order]
    return _csr_from_sorted_arrays(
        ids, np.zeros(ids.size, dtype=np.float64), intens, ions, ords, fcs, tuple(ion_vocab)
    )


def predict_extra_decoys(
    decoys_meta: pd.DataFrame, work_dir: str, args: argparse.Namespace, log=print
) -> FragmentCSR:
    """Predict MS2 intensities ONLY for new empirical-only decoys / colliding re-scrambled decoys.

    `decoys_meta` columns: `req_id`, `peptidoform` (starts with `DECOY_`), `charge`,
    `precursor_mz`, `mz_placeholder`. Returns `FragmentCSR` keyed by `req_id`.
    """
    if decoys_meta.empty:
        return FragmentCSR.empty()
    pred_dir = os.path.join(work_dir, "extra_decoy_prediction")
    os.makedirs(pred_dir, exist_ok=True)
    for old in glob.glob(os.path.join(pred_dir, "extra_decoy*")):
        if os.path.isfile(old):
            os.remove(old)

    predictor = args.decoy_predictor
    stripped_pfs = [strip_decoy(pf) for pf in decoys_meta["peptidoform"]]
    req_ids = decoys_meta["req_id"].to_numpy(dtype=np.int64)
    charges = decoys_meta["charge"].to_numpy(dtype=np.int32)

    raw_csr = FragmentCSR.empty()
    req_to_src: dict[int, int] = {}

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
                str(max(1, int(args.threads))),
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
                    str(max(1, int(args.threads))),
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
        raw_csr = collect_pred_fragments_for(pfr, set(imp_map.values()))
        for rid, spf, z in zip(req_ids, stripped_pfs, charges):
            cid = imp_map.get((spf, int(z)))
            if cid is not None:
                req_to_src[int(rid)] = cid
        del imp_prec, imp_map
        pa.default_memory_pool().release_unused()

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
                str(max(1, int(args.threads))),
            ]
        else:
            cmd = [
                py_exe,
                os.path.join(HERE, "ms2pip_worker.py"),
                in_pq,
                out_pq,
                args.ms2pip_model,
                str(max(1, int(args.threads))),
            ]
        _run_cmd(cmd, log=log)
        raw_csr = _read_worker_intensities(out_pq)
        for rid in req_ids:
            req_to_src[int(rid)] = int(rid)
    else:
        raise SystemExit(f"unsupported decoy predictor: {predictor!r}")

    # Convert predicted (ion_type, ordinal, frag_charge, intensity) into CSR fragments
    # using MuMDIA's exact monoisotopic b/y mass calculator (`make_reverse_decoys`).
    raw_vocab = raw_csr.ion_vocab
    b_code = raw_vocab.index("b") if "b" in raw_vocab else -1
    y_code = raw_vocab.index("y") if "y" in raw_vocab else -1
    if b_code < 0 and y_code < 0:
        del raw_csr
        pa.default_memory_pool().release_unused()
        return FragmentCSR.empty()

    pfs_list = decoys_meta["peptidoform"].tolist()
    order_req = np.argsort(req_ids, kind="mergesort")

    pf_to_uidx: dict[str, int] = {}
    cum_chunks: list[np.ndarray] = []
    cum_offs: list[int] = []
    cum_lens: list[int] = []
    cum_cursor = 0

    rids_sel: list[int] = []
    u_idxs_sel: list[int] = []
    lens_sel: list[int] = []
    starts_sel: list[int] = []
    counts_sel: list[int] = []

    for pos in order_req.tolist():
        rid_i = int(req_ids[pos])
        src_id = req_to_src.get(rid_i)
        if src_id is None:
            continue
        span = raw_csr.find(src_id)
        if span is None:
            continue
        a, b = span
        if a >= b:
            continue
        pf = pfs_list[pos]
        u_idx = pf_to_uidx.get(pf)
        if u_idx is None:
            toks = mrd.parse(pf)
            nt = mrd.nterm(pf)
            if not mrd.valid(toks, nt):
                pf_to_uidx[pf] = -1
                continue
            L = len(toks)
            arr = np.empty(L + 1, dtype=np.float64)
            acc = mrd.mod_mass(nt) if nt else 0.0
            arr[0] = acc
            for k, tok in enumerate(toks):
                acc += mrd.tmass(tok)
                arr[k + 1] = acc
            u_idx = len(cum_lens)
            pf_to_uidx[pf] = u_idx
            cum_chunks.append(arr)
            cum_offs.append(cum_cursor)
            cum_lens.append(L)
            cum_cursor += L + 1
        elif u_idx < 0:
            continue
        rids_sel.append(rid_i)
        u_idxs_sel.append(u_idx)
        lens_sel.append(cum_lens[u_idx])
        starts_sel.append(a)
        counts_sel.append(b - a)

    if not rids_sel:
        del raw_csr
        pa.default_memory_pool().release_unused()
        return FragmentCSR.empty()

    cum_flat = np.concatenate(cum_chunks)
    cum_off = np.asarray(cum_offs, dtype=np.int64)
    cum_len = np.asarray(cum_lens, dtype=np.int64)
    del cum_chunks, cum_offs, cum_lens, pf_to_uidx

    mz_min = float(args.fragment_mz_min)
    mz_max = float(args.fragment_mz_max)
    chunk_limit = max(1, int(MEM_FRAG_BATCH))
    n_sel = len(rids_sel)

    out_rids: list[np.ndarray] = []
    out_mzs: list[np.ndarray] = []
    out_ints: list[np.ndarray] = []
    out_ions: list[np.ndarray] = []
    out_ords: list[np.ndarray] = []
    out_fcs: list[np.ndarray] = []

    i0 = 0
    while i0 < n_sel:
        i1 = i0
        chunk_total = 0
        while i1 < n_sel and (
            i1 == i0 or chunk_total + counts_sel[i1] <= chunk_limit or rids_sel[i1] == rids_sel[i1 - 1]
        ):
            chunk_total += counts_sel[i1]
            i1 += 1
        rids = np.asarray(rids_sel[i0:i1], dtype=np.int64)
        u_idxs = np.asarray(u_idxs_sel[i0:i1], dtype=np.int64)
        lens = np.asarray(lens_sel[i0:i1], dtype=np.int64)
        starts = np.asarray(starts_sel[i0:i1], dtype=np.int64)
        counts = np.asarray(counts_sel[i0:i1], dtype=np.int64)
        i0 = i1

        off = np.zeros(counts.size + 1, dtype=np.int64)
        np.cumsum(counts, out=off[1:])
        total = int(off[-1])
        src_idx = np.repeat(starts - off[:-1], counts) + np.arange(total, dtype=np.int64)
        frag_rid = np.repeat(rids, counts)
        frag_u = np.repeat(u_idxs, counts)
        frag_L = np.repeat(lens, counts)

        ion_raw = raw_csr.ion_type[src_idx]
        ord_col = raw_csr.ordinal[src_idx].astype(np.int64)
        fc_col = raw_csr.frag_charge[src_idx].astype(np.int64)
        inten_col = raw_csr.intensity[src_idx].astype(np.float64)
        del src_idx, off

        valid_ion = np.zeros(total, dtype=bool)
        if b_code >= 0:
            valid_ion |= ion_raw == b_code
        if y_code >= 0:
            valid_ion |= ion_raw == y_code
        valid = (
            valid_ion
            & (ord_col >= 1)
            & (ord_col < frag_L)
            & ((fc_col == 1) | (fc_col == 2))
            & np.isfinite(inten_col)
            & (inten_col > 0.0)
        )
        del frag_L, valid_ion
        if not valid.any():
            del frag_rid, frag_u, ion_raw, ord_col, fc_col, inten_col, valid
            continue
        if not valid.all():
            frag_rid = frag_rid[valid]
            frag_u = frag_u[valid]
            ion_raw = ion_raw[valid]
            ord_col = ord_col[valid]
            fc_col = fc_col[valid]
            inten_col = inten_col[valid]
        del valid

        is_b = ion_raw == b_code if b_code >= 0 else np.zeros(ion_raw.size, dtype=bool)
        mzs = mrd._fragment_mz_csr(cum_flat, cum_off, cum_len, frag_u, is_b, ord_col, fc_col)
        del frag_u, ion_raw

        mz_keep = np.isfinite(mzs) & (mzs > 0.0)
        if mz_min > 0.0:
            mz_keep &= mzs >= mz_min
        if mz_max > 0.0:
            mz_keep &= mzs <= mz_max
        if not mz_keep.any():
            del frag_rid, is_b, ord_col, fc_col, inten_col, mzs, mz_keep
            continue
        if not mz_keep.all():
            frag_rid = frag_rid[mz_keep]
            is_b = is_b[mz_keep]
            ord_col = ord_col[mz_keep]
            fc_col = fc_col[mz_keep]
            inten_col = inten_col[mz_keep]
            mzs = mzs[mz_keep]
        del mz_keep

        bounds = np.flatnonzero(np.r_[True, frag_rid[1:] != frag_rid[:-1], True])
        grp_mx = np.maximum.reduceat(inten_col, bounds[:-1])
        mx_per_row = np.repeat(grp_mx, np.diff(bounds))
        pos_mx = mx_per_row > 0.0
        if not pos_mx.any():
            del frag_rid, is_b, ord_col, fc_col, inten_col, mzs, bounds, grp_mx, mx_per_row, pos_mx
            continue
        if not pos_mx.all():
            frag_rid = frag_rid[pos_mx]
            is_b = is_b[pos_mx]
            ord_col = ord_col[pos_mx]
            fc_col = fc_col[pos_mx]
            inten_col = inten_col[pos_mx]
            mzs = mzs[pos_mx]
            mx_per_row = mx_per_row[pos_mx]
        inten_f32 = (inten_col / mx_per_row).astype(np.float32)
        del inten_col, bounds, grp_mx, mx_per_row, pos_mx

        out_rids.append(frag_rid)
        out_mzs.append(mzs)
        out_ints.append(inten_f32)
        out_ions.append((~is_b).astype(np.uint8))  # b=0, y=1
        out_ords.append(ord_col.astype(np.int16))
        out_fcs.append(fc_col.astype(np.uint8))
        del is_b

    del raw_csr, cum_flat, cum_off, cum_len
    pa.default_memory_pool().release_unused()
    if not out_rids:
        return FragmentCSR.empty()
    if len(out_rids) == 1:
        return _csr_from_sorted_arrays(
            out_rids[0], out_mzs[0], out_ints[0], out_ions[0], out_ords[0], out_fcs[0], ("b", "y")
        )
    return _csr_from_sorted_arrays(
        np.concatenate(out_rids),
        np.concatenate(out_mzs),
        np.concatenate(out_ints),
        np.concatenate(out_ions),
        np.concatenate(out_ords),
        np.concatenate(out_fcs),
        ("b", "y"),
    )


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
    t_idx, d_idx, pair_decoy_cid, has_decoys = pair_predicted_library(pred_all, log=log)
    n_pred_targets_in = len(t_idx)

    if args.empirical_only == "keep" and has_decoys and args.decoy_predictor == "none":
        raise SystemExit(
            "--empirical-only keep on a target+decoy predicted library requires predicting decoys "
            "for empirical-only entries: specify --decoy-predictor diann|peptdeep|ms2pip, or pass "
            "--empirical-only drop"
        )

    emp_all = load_precursor_table(emp_prec_path, "empirical")
    emp_has_ann = has_annotation_columns(emp_all.columns)
    pred_has_ann = has_annotation_columns(pred_all.columns)
    ann = emp_has_ann or pred_has_ann
    has_im = "predicted_im" in pred_all.columns
    emp_targets = emp_all.loc[(emp_all["label"] == "target").to_numpy()].copy().reset_index(drop=True)
    del emp_all
    if emp_targets.empty:
        raise SystemExit("empirical library contains no target precursors")
    emp_dup = emp_targets.duplicated(["peptidoform", "charge"])
    if emp_dup.any():
        raise SystemExit(
            f"empirical library has {int(emp_dup.sum())} duplicate target (peptidoform, charge) key(s)"
        )
    n_emp_targets_in = len(emp_targets)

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
    pass_emp_rows = np.flatnonzero(pass_rep)

    # 4. Inverted O(N_emp) join: build key lookup over passing empirical rows, scan predicted targets in chunks.
    emp_key_to_row: dict[tuple[str, int], int] = {}
    emp_pf_set: set[str] = set()
    emp_pf_arr = emp_targets["peptidoform"].astype(str).to_numpy()
    emp_chg_arr = emp_targets["charge"].to_numpy(dtype=np.int64)
    for ei in pass_emp_rows.tolist():
        pf_s = str(emp_pf_arr[ei])
        emp_key_to_row[(pf_s, int(emp_chg_arr[ei]))] = ei
        emp_pf_set.add(pf_s)
    del emp_pf_arr, emp_chg_arr

    emp_to_pred_tpos: dict[int, int] = {}
    if emp_pf_set:
        pf_col = pred_all["peptidoform"]
        chg_col = pred_all["charge"].to_numpy(dtype=np.int64)
        for start in range(0, len(t_idx), 1_000_000):
            end = min(start + 1_000_000, len(t_idx))
            sl = t_idx[start:end]
            pfs_s = pf_col.iloc[sl].astype(str)
            hit_mask = pfs_s.isin(emp_pf_set).to_numpy()
            if hit_mask.any():
                hit_pos = np.flatnonzero(hit_mask)
                hit_pfs = pfs_s.iloc[hit_pos].to_numpy()
                hit_chgs = chg_col[sl[hit_pos]]
                for local_i, pf_s, z in zip(hit_pos.tolist(), hit_pfs, hit_chgs.tolist()):
                    ei = emp_key_to_row.get((str(pf_s), int(z)))
                    if ei is not None:
                        emp_to_pred_tpos[ei] = start + local_i
        del pf_col, chg_col
    del emp_key_to_row, emp_pf_set

    shared_emp_cids = (
        emp_cids[np.fromiter(emp_to_pred_tpos.keys(), dtype=np.int64)]
        if emp_to_pred_tpos
        else np.empty(0, dtype=np.int64)
    )
    emp_frag_counts: dict[int, int] = {}
    emp_csr = clean_empirical_fragments(
        emp_frag_path,
        emp_cids[pass_rep],
        mz_min=args.fragment_mz_min,
        mz_max=args.fragment_mz_max,
        max_frags=args.max_emp_fragments,
        min_frags=args.min_emp_fragments,
        retain_cids=shared_emp_cids if args.empirical_only == "drop" else None,
        out_counts=emp_frag_counts,
    )
    del shared_emp_cids, pass_rep

    shared_pairs: list[tuple[int, int]] = []  # (emp_row_idx, pred_target_pos_in_t_idx)
    emp_only_rows: list[int] = []
    n_rejected_min_frags = 0
    for ei in pass_emp_rows.tolist():
        if emp_frag_counts.get(int(emp_cids[ei]), 0) < args.min_emp_fragments:
            n_rejected_min_frags += 1
            continue
        tpos = emp_to_pred_tpos.get(ei)
        if tpos is not None:
            shared_pairs.append((ei, tpos))
        else:
            emp_only_rows.append(ei)
    del emp_frag_counts, emp_to_pred_tpos, pass_emp_rows

    # Fetch predicted fragments ONLY for shared targets (cosine filter/logging) and
    # paired Tier-0 decoys (fragment-count matching). Since candidate_id == row index,
    # t_idx[tpos] IS pt_cid and pair_decoy_cid[pt_cid] IS decoy row index & cid.
    need_pred_frags: set[int] = set()
    for _, tpos in shared_pairs:
        pt_cid = int(t_idx[tpos])
        need_pred_frags.add(pt_cid)
        if has_decoys:
            need_pred_frags.add(int(pair_decoy_cid[pt_cid]))
    pred_frag_csr = collect_pred_fragments_for(args.predicted_fragments, need_pred_frags)

    vocab_map: dict[str, int] = {"b": 0, "y": 1}
    emp_cos_keys = _build_cosine_keys(emp_csr, vocab_map)
    pred_cos_keys = _build_cosine_keys(pred_frag_csr, vocab_map)
    pred_ion_rank = (
        None if pred_frag_csr.ion_vocab == ("b", "y") else _ion_vocab_rank(pred_frag_csr.ion_vocab)
    )

    cosines: list[float] = []
    n_shared_admitted = 0
    n_rejected_cosine = 0
    in_mem_builder = FragmentCSRBuilder()
    tier0_pred_tpos = np.zeros(len(t_idx), dtype=bool)
    tier0_charge_counts: dict[int, tuple[int, int]] = {}
    for ei, tpos in shared_pairs:
        ecid = int(emp_cids[ei])
        pt_cid = int(t_idx[tpos])
        e_span = emp_csr.find(ecid)
        p_span = pred_frag_csr.find(pt_cid)
        if p_span is not None:
            if e_span is None:
                cos = 0.0
            elif emp_cos_keys is not None and pred_cos_keys is not None:
                cos = _cosine_from_key_slices(
                    emp_cos_keys[e_span[0]:e_span[1]],
                    emp_csr.intensity[e_span[0]:e_span[1]],
                    pred_cos_keys[p_span[0]:p_span[1]],
                    pred_frag_csr.intensity[p_span[0]:p_span[1]],
                )
            else:
                cos = _fragment_cosine_csr_dict(emp_csr, e_span, pred_frag_csr, p_span)
            cosines.append(cos)
            if args.min_pred_cosine > 0.0 and cos < args.min_pred_cosine:
                n_rejected_cosine += 1
                continue
        if e_span is None:
            raise RuntimeError(f"empirical candidate {ecid} missing from cleaned CSR")
        n_shared_admitted += 1
        ea, eb = e_span
        e_mz = emp_csr.mz[ea:eb]
        e_int = emp_csr.intensity[ea:eb]
        e_ion = emp_csr.ion_type[ea:eb]
        e_ord = emp_csr.ordinal[ea:eb]
        e_fc = emp_csr.frag_charge[ea:eb]
        tier0_pred_tpos[tpos] = True
        in_mem_builder.append_slice(pt_cid, e_mz, e_int, e_ion, e_ord, e_fc, emp_csr.ion_vocab)
        n_z1 = int((e_fc == 1).sum())
        n_z2 = int((e_fc == 2).sum())
        tier0_charge_counts[pt_cid] = (n_z1, n_z2)
        if has_decoys:
            dcid = int(pair_decoy_cid[pt_cid])
            d_span = pred_frag_csr.find(dcid)
            if d_span is None:
                raise SystemExit(f"predicted decoy {dcid} has no fragments in {args.predicted_fragments}")
            if args.decoy_fragments == "match":
                trimmed = trim_decoy_fragments_csr(
                    pred_frag_csr, dcid, n_z1, n_z2, ion_rank=pred_ion_rank, span=d_span
                )
                if trimmed is not None:
                    d_mz, d_int, d_ion, d_ord, d_fc = trimmed
                    in_mem_builder.append_slice(
                        dcid, d_mz, d_int, d_ion, d_ord, d_fc, pred_frag_csr.ion_vocab
                    )
            else:
                da, db = d_span
                in_mem_builder.append_slice(
                    dcid,
                    pred_frag_csr.mz[da:db],
                    pred_frag_csr.intensity[da:db],
                    pred_frag_csr.ion_type[da:db],
                    pred_frag_csr.ordinal[da:db],
                    pred_frag_csr.frag_charge[da:db],
                    pred_frag_csr.ion_vocab,
                )
    del emp_cos_keys, pred_cos_keys, pred_ion_rank
    del pred_frag_csr, need_pred_frags, shared_pairs
    if args.empirical_only == "drop":
        del emp_csr, emp_targets
        emp_csr = None
        emp_targets = None
        gc.collect()
        pa.default_memory_pool().release_unused()

    # 5. Scalar metadata needed before precursor assembly.
    irt_vals = pred_all["predicted_irt"].to_numpy(dtype=np.float64)[t_idx]
    finite_irt = irt_vals[np.isfinite(irt_vals)]
    placeholder_irt = float(np.median(finite_irt)) if finite_irt.size else 0.0
    del irt_vals, finite_irt

    kept_emp_only_indices = emp_only_rows if args.empirical_only == "keep" else []

    # 6. Unified single-pass no-overlap check & extra decoys.
    pred_t_stripped = _strip_series(pred_all["peptidoform"].iloc[t_idx])
    all_target_il = {il_key(s) for s in pred_t_stripped}
    emp_only_stripped = (
        _strip_series(emp_targets["peptidoform"].iloc[kept_emp_only_indices])
        if kept_emp_only_indices
        else np.empty(0, dtype=object)
    )
    if emp_only_stripped.size:
        all_target_il.update(il_key(s) for s in emp_only_stripped)

    decoy_owner: dict[str, str] = {}
    colliding_pred_tpos: list[int] = []
    if has_decoys:
        dec_row_for_t = pair_decoy_cid[t_idx]
        pf_col = pred_all["peptidoform"]
        if not kept_emp_only_indices:
            # Fast check without building decoy_owner unless a collision is actually found.
            for start in range(0, len(t_idx), 1_000_000):
                end = min(start + 1_000_000, len(t_idx))
                d_stripped = _strip_series(pf_col.iloc[dec_row_for_t[start:end]])
                for local_i, d_seq in enumerate(d_stripped.tolist()):
                    if il_key(d_seq) in all_target_il:
                        colliding_pred_tpos.append(start + local_i)
            if colliding_pred_tpos:
                coll_set = set(colliding_pred_tpos)
                for start in range(0, len(t_idx), 1_000_000):
                    end = min(start + 1_000_000, len(t_idx))
                    d_stripped = _strip_series(pf_col.iloc[dec_row_for_t[start:end]])
                    for local_i, d_seq in enumerate(d_stripped.tolist()):
                        tpos = start + local_i
                        if tpos not in coll_set:
                            decoy_owner.setdefault(il_key(d_seq), str(pred_t_stripped[tpos]))
        else:
            for start in range(0, len(t_idx), 1_000_000):
                end = min(start + 1_000_000, len(t_idx))
                d_stripped = _strip_series(pf_col.iloc[dec_row_for_t[start:end]])
                for local_i, d_seq in enumerate(d_stripped.tolist()):
                    tpos = start + local_i
                    dk = il_key(d_seq)
                    if dk in all_target_il:
                        colliding_pred_tpos.append(tpos)
                    else:
                        decoy_owner.setdefault(dk, str(pred_t_stripped[tpos]))
        del dec_row_for_t, pf_col

    extra_decoy_reqs: list[dict] = []
    next_synth_id = len(pred_all)
    rescramble_map: dict[int, tuple[int, str]] = {}  # target_old_cid -> (synth_decoy_cid, new_decoy_pf)
    colliding_pred_target_cids = [int(t_idx[tpos]) for tpos in colliding_pred_tpos]
    for tpos in colliding_pred_tpos:
        tcid = int(t_idx[tpos])
        t_row = pred_all.iloc[tcid]
        new_dpf = _reverse_or_scramble_sequence(
            str(t_row["peptidoform"]), all_target_il, decoy_owner, prefer_scramble=True
        )
        if new_dpf is None:
            continue
        synth_cid = next_synth_id
        next_synth_id += 1
        rescramble_map[tcid] = (synth_cid, new_dpf)
        if tcid in tier0_charge_counts:
            n_z1, n_z2 = tier0_charge_counts[tcid]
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
    t_row = None
    del tier0_charge_counts

    emp_only_records: list[tuple[int, int, str | None, int | None, int]] = []
    dropped_emp_only_collision = 0
    for eo_idx, ei in enumerate(kept_emp_only_indices):
        row = emp_targets.iloc[ei]
        ecid = int(emp_cids[ei])
        span = emp_csr.find(ecid)
        if span is None:
            raise RuntimeError(f"empirical-only candidate {ecid} missing from cleaned CSR")
        ea, eb = span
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
            fc = emp_csr.frag_charge[ea:eb]
            extra_decoy_reqs.append(
                {
                    "req_id": d_synth,
                    "kind": "emp_only",
                    "target_cid": t_synth,
                    "peptidoform": dpf,
                    "charge": int(row["charge"]),
                    "precursor_mz": float(row["precursor_mz"]),
                    "mz_placeholder": float(emp_csr.mz[ea]),
                    "target_z1": int((fc == 1).sum()),
                    "target_z2": int((fc == 2).sum()),
                }
            )
            emp_only_records.append((ei, t_synth, dpf, d_synth, eo_idx))
        else:
            emp_only_records.append((ei, t_synth, None, None, eo_idx))
    row = None

    # Fail fast on no-overlap invariant before shedding memory or spawning predictors.
    for req in extra_decoy_reqs:
        if il_key(stripped(req["peptidoform"])) in all_target_il:
            raise RuntimeError(
                f"no-overlap invariant violated by extra decoy {req['peptidoform']}"
            )
    del decoy_owner, colliding_pred_tpos, all_target_il

    extra_decoy_vocab: tuple[str, ...] = ("b", "y")
    trimmed_extra: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    if extra_decoy_reqs:
        req_df = pd.DataFrame(extra_decoy_reqs)
        expected_pred_len = len(pred_all)
        need_emp_reload = bool(emp_only_records)
        del pred_all, pred_t_stripped
        if emp_targets is not None:
            del emp_targets
            emp_targets = None
        emp_spill: tuple[str, str] | None = None
        in_mem_spill: tuple[str, str] | None = None
        if need_emp_reload:
            if emp_csr is not None and emp_csr.num_fragments() > SPILL_FRAG_THRESHOLD:
                emp_spill = _spill_csr(emp_csr, os.path.join(work_dir, "spill_emp"))
                del emp_csr
                emp_csr = None
        elif emp_csr is not None:
            del emp_csr
            emp_csr = None
        if in_mem_builder.num_fragments() > SPILL_FRAG_THRESHOLD:
            tmp_in_mem = in_mem_builder.build()
            in_mem_spill = _spill_csr(tmp_in_mem, os.path.join(work_dir, "spill_in_mem"))
            del tmp_in_mem, in_mem_builder
            in_mem_builder = None
        gc.collect()
        pa.default_memory_pool().release_unused()
        try:
            extra_raw = predict_extra_decoys(req_df, work_dir, args, log=log)
            pred_all = load_precursor_table(args.predicted_precursors, "predicted")
            if len(pred_all) != expected_pred_len:
                raise RuntimeError(
                    f"predicted precursor table length changed during extra decoy prediction: "
                    f"{len(pred_all)} != {expected_pred_len}"
                )
            pred_t_stripped = _strip_series(pred_all["peptidoform"].iloc[t_idx])
            if need_emp_reload:
                emp_all_reload = load_precursor_table(emp_prec_path, "empirical")
                emp_targets = (
                    emp_all_reload.loc[(emp_all_reload["label"] == "target").to_numpy()]
                    .copy()
                    .reset_index(drop=True)
                )
                del emp_all_reload
            if emp_spill is not None:
                emp_csr = _load_csr(*emp_spill)
                emp_spill = None
            if in_mem_spill is not None:
                reloaded_in_mem = _load_csr(*in_mem_spill)
                in_mem_spill = None
                in_mem_builder = FragmentCSRBuilder()
                in_mem_builder.append_csr(reloaded_in_mem)
                del reloaded_in_mem
        finally:
            for sp in (emp_spill, in_mem_spill):
                if sp is not None:
                    for p in sp:
                        try:
                            os.remove(p)
                        except OSError:
                            pass

        extra_decoy_csr = (
            FragmentCSR.from_df_dict(extra_raw) if isinstance(extra_raw, dict) else extra_raw
        )
        del extra_raw, req_df
        extra_decoy_vocab = extra_decoy_csr.ion_vocab
        extra_ion_rank = (
            None if extra_decoy_vocab == ("b", "y") else _ion_vocab_rank(extra_decoy_vocab)
        )
        for req in extra_decoy_reqs:
            rid = int(req["req_id"])
            span = extra_decoy_csr.find(rid)
            if span is None:
                continue
            if args.decoy_fragments == "match":
                trimmed = trim_decoy_fragments_csr(
                    extra_decoy_csr,
                    rid,
                    req["target_z1"],
                    req["target_z2"],
                    ion_rank=extra_ion_rank,
                    span=span,
                )
                if trimmed is not None:
                    trimmed_extra[rid] = trimmed
            else:
                da, db = span
                trimmed_extra[rid] = (
                    extra_decoy_csr.mz[da:db],
                    extra_decoy_csr.intensity[da:db],
                    extra_decoy_csr.ion_type[da:db],
                    extra_decoy_csr.ordinal[da:db],
                    extra_decoy_csr.frag_charge[da:db],
                )
        del extra_decoy_csr, extra_ion_rank
        pa.default_memory_pool().release_unused()

    dropped_colliding_pred = set(colliding_pred_target_cids) - {
        req["target_cid"]
        for req in extra_decoy_reqs
        if req["kind"] == "rescramble" and int(req["req_id"]) in trimmed_extra
    }
    if dropped_colliding_pred:
        log(f"collision guard: dropped {len(dropped_colliding_pred)} predicted pair(s) colliding with new targets")

    kept_emp_only_records: list[tuple[int, int, str | None, int | None, int]] = []
    for ei, t_synth, dpf, d_synth, eo_idx in emp_only_records:
        if d_synth is not None and d_synth not in trimmed_extra:
            dropped_emp_only_collision += 1
            continue
        ecid = int(emp_cids[ei])
        ea, eb = emp_csr.find(ecid)
        in_mem_builder.append_slice(
            t_synth,
            emp_csr.mz[ea:eb],
            emp_csr.intensity[ea:eb],
            emp_csr.ion_type[ea:eb],
            emp_csr.ordinal[ea:eb],
            emp_csr.frag_charge[ea:eb],
            emp_csr.ion_vocab,
        )
        if d_synth is not None:
            d_mz, d_int, d_ion, d_ord, d_fc = trimmed_extra[d_synth]
            in_mem_builder.append_slice(
                d_synth, d_mz, d_int, d_ion, d_ord, d_fc, extra_decoy_vocab
            )
        kept_emp_only_records.append((ei, t_synth, dpf, d_synth, eo_idx))

    for req in extra_decoy_reqs:
        if req["kind"] == "rescramble" and req["target_cid"] not in dropped_colliding_pred:
            rid = int(req["req_id"])
            d_mz, d_int, d_ion, d_ord, d_fc = trimmed_extra[rid]
            in_mem_builder.append_slice(
                rid, d_mz, d_int, d_ion, d_ord, d_fc, extra_decoy_vocab
            )

    in_mem_csr = in_mem_builder.build()
    del in_mem_builder, trimmed_extra
    del extra_decoy_reqs, colliding_pred_target_cids, emp_only_records
    if emp_csr is not None:
        del emp_csr
    gc.collect()
    pa.default_memory_pool().release_unused()

    # 7. Single-allocation pre-sorted `merged` preserving `Categorical` string columns.
    if dropped_colliding_pred:
        kept_t_mask = ~np.isin(t_idx, np.fromiter(dropped_colliding_pred, dtype=np.int64))
    else:
        kept_t_mask = np.ones(len(t_idx), dtype=bool)
    kept_t_rows = t_idx[kept_t_mask]
    n_pt = len(kept_t_rows)
    n_emp_kept = len(kept_emp_only_records)
    n_emp_rows_out = n_emp_kept * (2 if has_decoys else 1)
    n_total = n_pt + (n_pt if has_decoys else 0) + n_emp_rows_out

    # Determine exact final order before allocating `merged` (matches concat + stable mergesort).
    pred_mz_col = pred_all.pop("precursor_mz").to_numpy(dtype=np.float64)
    kept_t_mz = pred_mz_col[kept_t_rows]
    if n_emp_kept:
        emp_mz_arr = emp_targets["precursor_mz"].to_numpy(dtype=np.float64)
        emp_mz_list = []
        for ei, _, dpf, d_synth, _ in kept_emp_only_records:
            mv = float(emp_mz_arr[ei])
            emp_mz_list.append(mv)
            if dpf is not None and d_synth is not None:
                emp_mz_list.append(mv)
        emp_mz_vec = np.asarray(emp_mz_list, dtype=np.float64)
        all_mz = (
            np.concatenate([kept_t_mz, kept_t_mz, emp_mz_vec])
            if has_decoys
            else np.concatenate([kept_t_mz, emp_mz_vec])
        )
    else:
        all_mz = np.concatenate([kept_t_mz, kept_t_mz]) if has_decoys else kept_t_mz
    del pred_mz_col, kept_t_mz
    sort_ord = np.argsort(all_mz, kind="mergesort")
    precursor_mz_sorted = all_mz[sort_ord]
    del all_mz

    # Standalone source-ID & in-memory masks (kept outside `merged`).
    src_cid_all = np.empty(n_total, dtype=np.int64)
    is_in_mem_all = np.zeros(n_total, dtype=bool)
    pair_id_all = np.empty(n_total, dtype=np.uint32)
    label_codes_all = np.zeros(n_total, dtype=np.int8)  # 0=target, 1=decoy
    tier_all = np.empty(n_total, dtype=np.int32)

    t_tier_arr = np.where(tier0_pred_tpos[kept_t_mask], 0, 1).astype(np.int32)
    src_cid_all[:n_pt] = kept_t_rows
    is_in_mem_all[:n_pt] = tier0_pred_tpos[kept_t_mask]
    pair_id_all[:n_pt] = np.arange(n_pt, dtype=np.uint32)
    tier_all[:n_pt] = t_tier_arr

    kept_d_rows = None
    if has_decoys:
        kept_d_rows = pair_decoy_cid[kept_t_rows].astype(np.int64)
        d_src = kept_d_rows.copy()
        d_im = tier0_pred_tpos[kept_t_mask].copy()
        for pos_i, tcid in enumerate(kept_t_rows.tolist()):
            rs = rescramble_map.get(tcid)
            if rs is not None:
                d_src[pos_i] = rs[0]
                d_im[pos_i] = True
        src_cid_all[n_pt:2 * n_pt] = d_src
        is_in_mem_all[n_pt:2 * n_pt] = d_im
        pair_id_all[n_pt:2 * n_pt] = np.arange(n_pt, dtype=np.uint32)
        label_codes_all[n_pt:2 * n_pt] = 1
        tier_all[n_pt:2 * n_pt] = t_tier_arr
        del d_src, d_im
    del t_tier_arr

    emp_start = n_pt + (n_pt if has_decoys else 0)
    if n_emp_kept:
        pos_w = emp_start
        for pair_i, (ei, t_synth, dpf, d_synth, _) in enumerate(kept_emp_only_records):
            pid_v = np.uint32(n_pt + pair_i)
            src_cid_all[pos_w] = t_synth
            is_in_mem_all[pos_w] = True
            pair_id_all[pos_w] = pid_v
            label_codes_all[pos_w] = 0
            tier_all[pos_w] = 0
            pos_w += 1
            if dpf is not None and d_synth is not None:
                src_cid_all[pos_w] = d_synth
                is_in_mem_all[pos_w] = True
                pair_id_all[pos_w] = pid_v
                label_codes_all[pos_w] = 1
                tier_all[pos_w] = 0
                pos_w += 1

    src_cid_sorted = src_cid_all[sort_ord]
    is_in_mem_sorted = is_in_mem_all[sort_ord]
    del src_cid_all, is_in_mem_all

    # base_peptide_id via compact int32 codes over stripped sequences (exact match to factorize on sorted).
    kept_t_stripped = pred_t_stripped[kept_t_mask]
    s_codes_t, uniq_s_idx = pd.factorize(pd.Series(kept_t_stripped), sort=False)
    del pred_t_stripped, kept_t_stripped
    s_cat_map = {s: i for i, s in enumerate(uniq_s_idx.tolist())}
    all_str_codes = np.empty(n_total, dtype=np.int32)
    all_str_codes[:n_pt] = s_codes_t
    if has_decoys:
        all_str_codes[n_pt:2 * n_pt] = s_codes_t
    del s_codes_t, uniq_s_idx
    if n_emp_kept:
        pos_w = emp_start
        for _, _, dpf, d_synth, eo_idx in kept_emp_only_records:
            st = str(emp_only_stripped[eo_idx])
            sc = s_cat_map.get(st)
            if sc is None:
                sc = len(s_cat_map)
                s_cat_map[st] = sc
            all_str_codes[pos_w] = sc
            pos_w += 1
            if dpf is not None and d_synth is not None:
                all_str_codes[pos_w] = sc
                pos_w += 1
    del s_cat_map, emp_only_stripped
    base_peptide_id_sorted = pd.factorize(all_str_codes[sort_ord], sort=False)[0].astype(np.uint32)
    del all_str_codes

    # Pop remaining columns from `pred_all` into pre-sorted arrays.
    def _assemble_numeric(col_name: str, dtype, emp_fill=None):
        p_col = pred_all.pop(col_name).to_numpy(dtype=dtype)
        kt = p_col[kept_t_rows]
        if n_emp_kept:
            e_vals = []
            e_arr = emp_targets[col_name].to_numpy(dtype=dtype) if emp_fill is None else None
            for ei, _, dpf, d_synth, _ in kept_emp_only_records:
                v = e_arr[ei] if e_arr is not None else emp_fill
                e_vals.append(v)
                if dpf is not None and d_synth is not None:
                    e_vals.append(v)
            ev = np.asarray(e_vals, dtype=dtype)
            arr = np.concatenate([kt, kt, ev]) if has_decoys else np.concatenate([kt, ev])
        else:
            arr = np.concatenate([kt, kt]) if has_decoys else kt
        del p_col, kt
        return arr[sort_ord]

    charge_sorted = _assemble_numeric("charge", np.int32)
    irt_sorted = _assemble_numeric("predicted_irt", np.float32, emp_fill=np.float32(placeholder_irt))
    im_sorted = None
    if has_im:
        p_im = pd.to_numeric(pred_all.pop("predicted_im"), errors="coerce").to_numpy(dtype=np.float64)
        p_im = np.where(np.isfinite(p_im), p_im, np.nan)
        kt_im = p_im[kept_t_rows]
        if n_emp_kept:
            ev = np.full(n_emp_rows_out, np.nan, dtype=np.float64)
            all_im = np.concatenate([kt_im, kt_im, ev]) if has_decoys else np.concatenate([kt_im, ev])
        else:
            all_im = np.concatenate([kt_im, kt_im]) if has_decoys else kt_im
        im_sorted = all_im[sort_ord]
        del p_im, kt_im, all_im

    # Peptidoform column.
    pf_col = pred_all.pop("peptidoform").astype(str)
    kt_pf = pf_col.iloc[kept_t_rows].to_numpy(dtype=object)
    pf_parts = [kt_pf]
    if has_decoys:
        kd_pf = pf_col.iloc[kept_d_rows].to_numpy(dtype=object).copy()
        for pos_i, tcid in enumerate(kept_t_rows.tolist()):
            rs = rescramble_map.get(tcid)
            if rs is not None:
                kd_pf[pos_i] = rs[1]
        pf_parts.append(kd_pf)
    del pf_col
    if n_emp_kept:
        e_pf_arr = emp_targets["peptidoform"].astype(str).to_numpy()
        e_pf_list = []
        for ei, _, dpf, d_synth, _ in kept_emp_only_records:
            e_pf_list.append(str(e_pf_arr[ei]))
            if dpf is not None and d_synth is not None:
                e_pf_list.append(dpf)
        pf_parts.append(np.asarray(e_pf_list, dtype=object))
    peptidoform_sorted = (np.concatenate(pf_parts) if len(pf_parts) > 1 else pf_parts[0])[sort_ord]
    del pf_parts

    # Protein column as preserved Categorical (unified target + "DECOY_" + empirical-only categories).
    prot_col = pred_all.pop("protein")
    if isinstance(prot_col.dtype, pd.CategoricalDtype):
        raw_p_cats = [
            ("" if pd.isna(x) else str(x).strip()) or "UNASSIGNED"
            for x in prot_col.cat.categories.tolist()
        ]
        raw_p_codes = prot_col.cat.codes.to_numpy(dtype=np.int32)
        kt_raw_codes = raw_p_codes[kept_t_rows]
        if (kt_raw_codes < 0).any():
            unassigned_idx = len(raw_p_cats)
            raw_p_cats.append("UNASSIGNED")
            kt_raw_codes = np.where(kt_raw_codes < 0, unassigned_idx, kt_raw_codes)
        prot_cats: list[str] = []
        prot_map: dict[str, int] = {}
        remap = np.empty(len(raw_p_cats), dtype=np.int32)
        for i, s in enumerate(raw_p_cats):
            cid_p = prot_map.get(s)
            if cid_p is None:
                cid_p = len(prot_cats)
                prot_cats.append(s)
                prot_map[s] = cid_p
            remap[i] = cid_p
        kt_pcodes = remap[kt_raw_codes]
        del raw_p_cats, raw_p_codes, kt_raw_codes, remap
    else:
        kt_p_str = prot_col.iloc[kept_t_rows].fillna("").astype(str).str.strip()
        kt_p_str = kt_p_str.where(kt_p_str != "", "UNASSIGNED")
        kt_pcodes, uniq_p = pd.factorize(kt_p_str, sort=False)
        kt_pcodes = kt_pcodes.astype(np.int32)
        prot_cats = uniq_p.tolist()
        prot_map = {s: i for i, s in enumerate(prot_cats)}
        del kt_p_str, uniq_p
    del prot_col

    prot_codes_all = np.empty(n_total, dtype=np.int32)
    prot_codes_all[:n_pt] = kt_pcodes
    if has_decoys:
        decoy_code_lut = np.full(len(prot_cats), -1, dtype=np.int32)
        for tc in np.unique(kt_pcodes).tolist():
            dp = "DECOY_" + prot_cats[tc]
            cid_p = prot_map.get(dp)
            if cid_p is None:
                cid_p = len(prot_cats)
                prot_cats.append(dp)
                prot_map[dp] = cid_p
            decoy_code_lut[tc] = cid_p
        prot_codes_all[n_pt:2 * n_pt] = decoy_code_lut[kt_pcodes]
        del decoy_code_lut
    del kt_pcodes
    if n_emp_kept:
        e_prot_arr = emp_targets["protein"].fillna("").astype(str).to_numpy()
        pos_w = emp_start
        for ei, _, dpf, d_synth, _ in kept_emp_only_records:
            ep = str(e_prot_arr[ei]).strip() or "UNASSIGNED"
            cid_p = prot_map.get(ep)
            if cid_p is None:
                cid_p = len(prot_cats)
                prot_cats.append(ep)
                prot_map[ep] = cid_p
            prot_codes_all[pos_w] = cid_p
            pos_w += 1
            if dpf is not None and d_synth is not None:
                dp = "DECOY_" + ep
                dcid_p = prot_map.get(dp)
                if dcid_p is None:
                    dcid_p = len(prot_cats)
                    prot_cats.append(dp)
                    prot_map[dp] = dcid_p
                prot_codes_all[pos_w] = dcid_p
                pos_w += 1
    del prot_map
    protein_sorted = pd.Categorical.from_codes(prot_codes_all[sort_ord], categories=prot_cats)
    del prot_codes_all, prot_cats

    # Annotation columns as preserved Categoricals.
    ann_sorted: dict[str, pd.Categorical] = {}
    if ann:
        for c in ANNOTATION_COLUMNS:
            if c in pred_all.columns:
                ac = pred_all.pop(c)
                if isinstance(ac.dtype, pd.CategoricalDtype):
                    a_cats = ["" if pd.isna(x) else str(x) for x in ac.cat.categories.tolist()]
                    a_raw = ac.cat.codes.to_numpy(dtype=np.int32)[kept_t_rows]
                    a_map = {}
                    norm_cats: list[str] = []
                    remap = np.empty(len(a_cats), dtype=np.int32)
                    for i, s in enumerate(a_cats):
                        cid_a = a_map.get(s)
                        if cid_a is None:
                            cid_a = len(norm_cats)
                            norm_cats.append(s)
                            a_map[s] = cid_a
                        remap[i] = cid_a
                    if (a_raw < 0).any():
                        empty_id = a_map.get("")
                        if empty_id is None:
                            empty_id = len(norm_cats)
                            norm_cats.append("")
                            a_map[""] = empty_id
                        kt_acodes = np.where(a_raw < 0, empty_id, remap[np.maximum(a_raw, 0)]).astype(np.int32)
                    else:
                        kt_acodes = remap[a_raw]
                    a_cats = norm_cats
                    del a_raw, remap
                else:
                    kt_a_str = ac.iloc[kept_t_rows].fillna("").astype(str)
                    kt_acodes, uniq_a = pd.factorize(kt_a_str, sort=False)
                    kt_acodes = kt_acodes.astype(np.int32)
                    a_cats = uniq_a.tolist()
                    a_map = {s: i for i, s in enumerate(a_cats)}
                    del kt_a_str, uniq_a
                del ac
            else:
                a_cats = [""]
                a_map = {"": 0}
                kt_acodes = np.zeros(n_pt, dtype=np.int32)

            acodes_all = np.empty(n_total, dtype=np.int32)
            acodes_all[:n_pt] = kt_acodes
            if has_decoys:
                acodes_all[n_pt:2 * n_pt] = kt_acodes
            del kt_acodes
            if n_emp_kept:
                has_ec = c in emp_targets.columns
                ec_arr = emp_targets[c].fillna("").astype(str).to_numpy() if has_ec else None
                pos_w = emp_start
                for ei, _, dpf, d_synth, _ in kept_emp_only_records:
                    ev = str(ec_arr[ei]) if has_ec else ""
                    cid_a = a_map.get(ev)
                    if cid_a is None:
                        cid_a = len(a_cats)
                        a_cats.append(ev)
                        a_map[ev] = cid_a
                    acodes_all[pos_w] = cid_a
                    pos_w += 1
                    if dpf is not None and d_synth is not None:
                        acodes_all[pos_w] = cid_a
                        pos_w += 1
            ann_sorted[c] = pd.Categorical.from_codes(acodes_all[sort_ord], categories=a_cats)
            del acodes_all, a_cats, a_map

    merged_cols: dict = {
        "candidate_id": np.arange(n_total, dtype=np.uint32),
        "peptidoform_id": pair_id_all[sort_ord],
        "base_peptide_id": base_peptide_id_sorted,
        "peptidoform": peptidoform_sorted,
        "charge": charge_sorted,
        "precursor_mz": precursor_mz_sorted,
        "predicted_irt": irt_sorted,
        "label": pd.Categorical.from_codes(label_codes_all[sort_ord], categories=["target", "decoy"]),
        "protein": protein_sorted,
        "n_fragments": np.zeros(n_total, dtype=np.int32),
        "library_tier": tier_all[sort_ord],
    }
    if has_im:
        merged_cols["predicted_im"] = im_sorted
    if ann:
        for c in ANNOTATION_COLUMNS:
            merged_cols[c] = ann_sorted[c]
    merged = pd.DataFrame(merged_cols, copy=False)
    del merged_cols, pair_id_all, base_peptide_id_sorted, peptidoform_sorted
    del charge_sorted, precursor_mz_sorted, irt_sorted, label_codes_all, protein_sorted, tier_all
    if has_im:
        del im_sorted
    if ann:
        del ann_sorted

    del pred_all, t_idx, d_idx, pair_decoy_cid, kept_t_rows, kept_t_mask
    del rescramble_map, tier0_pred_tpos, sort_ord
    if kept_d_rows is not None:
        del kept_d_rows
    if emp_targets is not None:
        del emp_targets
    gc.collect()
    pa.default_memory_pool().release_unused()

    # 8. Build sparse source -> destination candidate_id lookup for streamed predicted fragments.
    src_dt = np.int32 if n_total <= 0x7FFF_FFFF else np.int64
    stream_mask = ~is_in_mem_sorted
    stream_src_cids = src_cid_sorted[stream_mask]
    max_stream_src = int(stream_src_cids.max()) if stream_src_cids.size else -1

    new_cids_arr = np.arange(n_total, dtype=src_dt)
    src_to_new = np.full(max_stream_src + 1, -1, dtype=src_dt)
    if stream_src_cids.size:
        src_to_new[stream_src_cids] = new_cids_arr[stream_mask]

    is_target_arr = (merged["label"] == "target").to_numpy()
    t_stream_srcs = src_cid_sorted[stream_mask & is_target_arr]
    max_stream_t_src = int(t_stream_srcs.max()) if t_stream_srcs.size else -1
    stream_target_mask = np.zeros(max_stream_t_src + 1, dtype=bool)
    if t_stream_srcs.size:
        stream_target_mask[t_stream_srcs] = True

    mem_target_srcs = src_cid_sorted[is_in_mem_sorted & is_target_arr]
    mem_src_cids = src_cid_sorted[is_in_mem_sorted]
    mem_new_cids = new_cids_arr[is_in_mem_sorted]
    del stream_mask, stream_src_cids, t_stream_srcs, is_target_arr
    del src_cid_sorted, is_in_mem_sorted, new_cids_arr

    # Inspect predicted_fragments.parquet footer stats once for Steps 9 and 10.
    pred_have_stats = False
    pred_monotonic_rgs = False
    pred_rg_mins: list[int | None] = []
    pred_rg_maxs: list[int | None] = []
    pred_rg_has_rows: list[bool] = []
    if max_stream_t_src >= 0 or max_stream_src >= 0:
        pf = pq.ParquetFile(args.predicted_fragments, pre_buffer=False)
        try:
            pred_cid_idx = pf.schema_arrow.get_field_index("candidate_id")
            if pred_cid_idx < 0:
                raise SystemExit(
                    f"predicted fragments {args.predicted_fragments}: missing column 'candidate_id'"
                )
            (
                pred_have_stats,
                pred_monotonic_rgs,
                pred_rg_mins,
                pred_rg_maxs,
                pred_rg_has_rows,
            ) = _read_cid_rg_stats(pf, pred_cid_idx)
        finally:
            pf.close()

    # 9. Compute exact 0.01 Da fragment cardinality over all merged targets (packed int64 dedup).
    card_bins = np.zeros(MZ_BIN_MAX, dtype=np.int32)
    if max_stream_t_src >= 0:
        pf = pq.ParquetFile(args.predicted_fragments, pre_buffer=False)
        try:
            carry_cid = None
            carry_bins: set[int] = set()
            for rg in range(pf.num_row_groups):
                if rg < len(pred_rg_has_rows) and not pred_rg_has_rows[rg]:
                    continue
                if (
                    rg < len(pred_rg_maxs)
                    and pred_rg_maxs[rg] is not None
                    and pred_rg_mins[rg] is not None
                    and (pred_rg_maxs[rg] < 0 or pred_rg_mins[rg] > max_stream_t_src)
                ):
                    continue
                t = pf.read_row_group(rg, columns=["candidate_id", "mz"], use_threads=False)
                cid = t.column("candidate_id").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
                inside = (cid >= 0) & (cid <= max_stream_t_src)
                sel = np.zeros(cid.size, dtype=bool)
                if inside.any():
                    sel[inside] = stream_target_mask[cid[inside]]
                if not sel.any():
                    del t, cid, inside, sel
                    pa.default_memory_pool().release_unused()
                    continue
                scid = cid[sel]
                sbins = mz_bins(t.column("mz").combine_chunks().to_numpy(zero_copy_only=False)[sel])
                del t, cid, inside, sel
                packed = (scid << 20) | sbins.astype(np.int64)
                uniq_packed = np.unique(packed)
                u_c = uniq_packed >> 20
                u_b = uniq_packed & ((1 << 20) - 1)
                if carry_cid is not None:
                    hit_carry = u_c == carry_cid
                    if hit_carry.any() and carry_bins:
                        seen_before = hit_carry & np.isin(u_b, np.fromiter(carry_bins, dtype=np.int64))
                        u_c = u_c[~seen_before]
                        u_b = u_b[~seen_before]
                np.add.at(card_bins, u_b, 1)
                last = int(scid[-1])
                last_bins = set(u_b[u_c == last].tolist())
                if last == carry_cid:
                    carry_bins |= last_bins
                else:
                    carry_cid, carry_bins = last, last_bins
                del scid, sbins, packed, uniq_packed, u_c, u_b
                pa.default_memory_pool().release_unused()
        finally:
            pf.close()

    for src_cid in mem_target_srcs.tolist():
        span = in_mem_csr.find(src_cid)
        if span is not None:
            uniq_b = np.unique(mz_bins(in_mem_csr.mz[span[0]:span[1]]))
            np.add.at(card_bins, uniq_b, 1)
    del mem_target_srcs

    # 10. Stream out_fragments with exact interleave-merge (falling back to external sort only if unsorted).
    frag_counts = np.zeros(n_total, dtype=np.int32)
    vocab = in_mem_csr.ion_vocab
    batch_limit = max(1, int(MEM_FRAG_BATCH))
    interleave_max_pending = max(batch_limit, 500_000)
    num_rgs = len(pred_rg_has_rows)
    can_interleave = (max_stream_src < 0) or (pred_have_stats and pred_monotonic_rgs)
    next_safe_min: list[int] = []
    if max_stream_src >= 0 and can_interleave:
        running_min = n_total
        next_nonempty_min: int | None = None
        next_safe_min = [n_total] * num_rgs
        hi = max_stream_src + 1
        for rg in range(num_rgs - 1, -1, -1):
            if pred_rg_has_rows[rg]:
                rg_max = int(pred_rg_maxs[rg])
                rg_min = int(pred_rg_mins[rg])
                # Include rg_max itself if it straddles into the next non-empty RG so no
                # Tier-0 candidate with a larger new_cid is emitted between its halves.
                if next_nonempty_min is not None and rg_max == next_nonempty_min:
                    lo_after = max(0, min(hi, rg_max))
                else:
                    lo_after = max(0, min(hi, rg_max + 1))
                if lo_after < hi:
                    sl = src_to_new[lo_after:hi]
                    valid = sl[sl >= 0]
                    if valid.size:
                        m = int(valid.min())
                        if m < running_min:
                            running_min = m
                    hi = lo_after
                next_nonempty_min = rg_min
            next_safe_min[rg] = running_min

    with atomic_output(args.out_fragments) as out_frag_tmp:
        writer = pq.ParquetWriter(out_frag_tmp, FRAGMENT_SCHEMA, compression="snappy")
        pf = None
        pending_tables: list[pa.Table] = []
        pending_rows = 0
        ready_tables: list[pa.Table] = []
        ready_rows = 0
        mem_ptr = 0
        n_mem = int(mem_src_cids.size)
        prev_rg_max_actual: int | None = None
        prev_emitted_max_cid = -1
        written_frags = 0
        needs_sort = not can_interleave

        def _build_mem_table(
            m_dst: list[np.ndarray],
            m_mz: list[np.ndarray],
            m_int: list[np.ndarray],
            m_ion: list[np.ndarray],
            m_ord: list[np.ndarray],
            m_fc: list[np.ndarray],
        ) -> pa.Table:
            dst_arr = np.concatenate(m_dst)
            mz_arr = np.concatenate(m_mz)
            int_arr = np.concatenate(m_int)
            ion_arr = np.concatenate(m_ion)
            ord_arr = np.concatenate(m_ord)
            fc_arr = np.concatenate(m_fc)
            ion_strs = [vocab[int(i)] for i in ion_arr.tolist()]
            names = [
                _frag_name(it, int(o), int(z))
                for it, o, z in zip(ion_strs, ord_arr.tolist(), fc_arr.tolist())
            ]
            bins = mz_bins(mz_arr)
            return pa.table(
                {
                    "candidate_id": pa.array(dst_arr, pa.uint32()),
                    "mz": pa.array(mz_arr, pa.float64()),
                    "predicted_intensity": pa.array(int_arr, pa.float32()),
                    "name": pa.array(names, pa.string()),
                    "ion_type": pa.array(ion_strs, pa.string()),
                    "ordinal": pa.array(ord_arr.astype(np.int32), pa.int32()),
                    "frag_charge": pa.array(fc_arr.astype(np.int32), pa.int32()),
                    "cardinality": pa.array(card_bins[bins], pa.int32()),
                },
                schema=FRAGMENT_SCHEMA,
            )

        def _flush_ready(force: bool = False) -> None:
            nonlocal ready_rows, prev_emitted_max_cid, needs_sort, written_frags
            if not ready_tables or (not force and ready_rows < batch_limit):
                return
            combined = ready_tables[0] if len(ready_tables) == 1 else pa.concat_tables(ready_tables)
            ready_tables.clear()
            ready_rows = 0
            if combined.num_rows == 0:
                return
            c_cid = combined.column("candidate_id").combine_chunks().to_numpy(zero_copy_only=False)
            if not needs_sort:
                if c_cid.size > 1 and bool(np.any(c_cid[1:] < c_cid[:-1])):
                    order = np.argsort(c_cid, kind="stable")
                    combined = combined.take(pa.array(order))
                    c_cid = c_cid[order]
                    del order
                if int(c_cid[0]) < prev_emitted_max_cid:
                    needs_sort = True
                else:
                    prev_emitted_max_cid = int(c_cid[-1])
            writer.write_table(narrow_table(combined), row_group_size=WRITE_ROW_GROUP)
            written_frags += combined.num_rows
            del combined, c_cid
            pa.default_memory_pool().release_unused()

        def _split_pending(safe_limit: int, extra_tbl: pa.Table | None = None) -> None:
            nonlocal pending_tables, pending_rows, ready_rows
            if not pending_tables and extra_tbl is None:
                return
            lim_scalar = (
                pa.scalar(int(safe_limit), type=pa.uint32())
                if 0 <= safe_limit <= 0xFFFF_FFFF
                else int(safe_limit)
            )
            sources = (*pending_tables, extra_tbl) if extra_tbl is not None else tuple(pending_tables)
            new_pending: list[pa.Table] = []
            new_pending_rows = 0
            for ptbl in sources:
                cid_col = ptbl.column("candidate_id")
                lt_mask = pc.less(cid_col, lim_scalar)
                lt_np = lt_mask.combine_chunks().to_numpy(zero_copy_only=False)
                if lt_np.all():
                    ready_tables.append(ptbl)
                    ready_rows += ptbl.num_rows
                elif not lt_np.any():
                    new_pending.append(ptbl)
                    new_pending_rows += ptbl.num_rows
                else:
                    r_part = ptbl.filter(lt_mask)
                    p_part = ptbl.filter(pc.greater_equal(cid_col, lim_scalar))
                    ready_tables.append(r_part)
                    ready_rows += r_part.num_rows
                    new_pending.append(p_part)
                    new_pending_rows += p_part.num_rows
                del cid_col, lt_mask, lt_np
            pending_tables = new_pending
            pending_rows = new_pending_rows

        def _drain_mem_until(limit_cid: int) -> None:
            nonlocal mem_ptr, ready_rows
            b_dst: list[np.ndarray] = []
            b_mz: list[np.ndarray] = []
            b_int: list[np.ndarray] = []
            b_ion: list[np.ndarray] = []
            b_ord: list[np.ndarray] = []
            b_fc: list[np.ndarray] = []
            b_len = 0
            while mem_ptr < n_mem and int(mem_new_cids[mem_ptr]) < limit_cid:
                src_cid = int(mem_src_cids[mem_ptr])
                new_cid = int(mem_new_cids[mem_ptr])
                mem_ptr += 1
                span = in_mem_csr.find(src_cid)
                if span is None:
                    continue
                a, b = span
                n_f = b - a
                if n_f == 0:
                    continue
                frag_counts[new_cid] += n_f
                b_dst.append(np.full(n_f, new_cid, dtype=np.uint32))
                b_mz.append(in_mem_csr.mz[a:b])
                b_int.append(in_mem_csr.intensity[a:b])
                b_ion.append(in_mem_csr.ion_type[a:b])
                b_ord.append(in_mem_csr.ordinal[a:b])
                b_fc.append(in_mem_csr.frag_charge[a:b])
                b_len += n_f
                if b_len >= batch_limit:
                    mt = _build_mem_table(b_dst, b_mz, b_int, b_ion, b_ord, b_fc)
                    b_dst.clear()
                    b_mz.clear()
                    b_int.clear()
                    b_ion.clear()
                    b_ord.clear()
                    b_fc.clear()
                    b_len = 0
                    ready_tables.append(mt)
                    ready_rows += mt.num_rows
                    if ready_rows >= batch_limit:
                        _flush_ready(force=True)
            if b_len > 0:
                mt = _build_mem_table(b_dst, b_mz, b_int, b_ion, b_ord, b_fc)
                ready_tables.append(mt)
                ready_rows += mt.num_rows

        def _flush_pending_to_ready() -> None:
            nonlocal pending_rows, ready_rows
            if pending_tables:
                ready_tables.extend(pending_tables)
                ready_rows += pending_rows
                pending_tables.clear()
                pending_rows = 0

        try:
            if max_stream_src >= 0:
                pf = pq.ParquetFile(args.predicted_fragments, pre_buffer=False)
                for rg in range(pf.num_row_groups):
                    if (
                        rg < num_rgs
                        and (
                            not pred_rg_has_rows[rg]
                            or (
                                pred_rg_maxs[rg] is not None
                                and pred_rg_mins[rg] is not None
                                and (pred_rg_maxs[rg] < 0 or pred_rg_mins[rg] > max_stream_src)
                            )
                        )
                    ):
                        if not needs_sort:
                            safe_limit = next_safe_min[rg]
                            _split_pending(safe_limit)
                            _drain_mem_until(safe_limit)
                            _flush_ready()
                            if needs_sort:
                                _flush_pending_to_ready()
                                _flush_ready(force=True)
                        continue
                    t = pf.read_row_group(rg, columns=list(_REQ_FRAG), use_threads=False)
                    cid = t.column("candidate_id").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
                    inside = (cid >= 0) & (cid <= max_stream_src)
                    new_cid = np.full(cid.size, -1, dtype=src_dt)
                    if inside.any():
                        new_cid[inside] = src_to_new[cid[inside]]
                    sel = new_cid >= 0
                    if not sel.any():
                        del t, cid, inside, new_cid, sel
                        pa.default_memory_pool().release_unused()
                        if not needs_sort and rg < num_rgs:
                            safe_limit = next_safe_min[rg]
                            _split_pending(safe_limit)
                            _drain_mem_until(safe_limit)
                            _flush_ready()
                            if needs_sort:
                                _flush_pending_to_ready()
                                _flush_ready(force=True)
                        continue
                    part = t if sel.all() else t.filter(pa.array(sel))
                    src_mono = True
                    cross_mono = True
                    if not needs_sort:
                        src_sel = cid[sel]
                        src_mono = src_sel.size <= 1 or not bool(np.any(src_sel[1:] < src_sel[:-1]))
                        cross_mono = (
                            prev_rg_max_actual is None or int(src_sel[0]) >= prev_rg_max_actual
                        )
                        prev_rg_max_actual = int(src_sel[-1])
                        del src_sel
                    del t, cid, inside
                    dst = new_cid[sel]
                    del new_cid, sel
                    dmin = int(dst.min())
                    dmax = int(dst.max())
                    span_sz = dmax - dmin + 1
                    if span_sz <= 4 * dst.size:
                        cnt = np.bincount(dst - dmin, minlength=span_sz)
                        frag_counts[dmin:dmax + 1] += cnt.astype(np.int32, copy=False)
                    else:
                        u, cnt = np.unique(dst, return_counts=True)
                        frag_counts[u] += cnt.astype(np.int32, copy=False)
                    bins = mz_bins(part.column("mz").combine_chunks().to_numpy(zero_copy_only=False))
                    name_col = part.column("name")
                    if name_col.type != pa.string():
                        name_col = name_col.cast(pa.string())
                    ion_col = part.column("ion_type")
                    if ion_col.type != pa.string():
                        ion_col = ion_col.cast(pa.string())
                    tbl = pa.table(
                        {
                            "candidate_id": pa.array(dst.astype(np.uint32), pa.uint32()),
                            "mz": part.column("mz").cast(pa.float64()),
                            "predicted_intensity": part.column("predicted_intensity").cast(pa.float32()),
                            "name": name_col,
                            "ion_type": ion_col,
                            "ordinal": part.column("ordinal").cast(pa.int32()),
                            "frag_charge": part.column("frag_charge").cast(pa.int32()),
                            "cardinality": pa.array(card_bins[bins], pa.int32()),
                        },
                        schema=FRAGMENT_SCHEMA,
                    )
                    del part, dst, bins, name_col, ion_col
                    if not needs_sort:
                        if src_mono and cross_mono and rg < num_rgs:
                            safe_limit = next_safe_min[rg]
                            _split_pending(safe_limit, tbl)
                            del tbl
                            if pending_rows > interleave_max_pending:
                                needs_sort = True
                                _flush_pending_to_ready()
                                _flush_ready(force=True)
                            else:
                                _drain_mem_until(safe_limit)
                                _flush_ready()
                                if needs_sort:
                                    _flush_pending_to_ready()
                                    _flush_ready(force=True)
                        else:
                            needs_sort = True
                            _flush_pending_to_ready()
                            ready_tables.append(tbl)
                            ready_rows += tbl.num_rows
                            del tbl
                            _flush_ready(force=True)
                    else:
                        writer.write_table(narrow_table(tbl), row_group_size=WRITE_ROW_GROUP)
                        written_frags += tbl.num_rows
                        del tbl
                        pa.default_memory_pool().release_unused()

            _flush_pending_to_ready()
            if needs_sort:
                _flush_ready(force=True)
            _drain_mem_until(n_total + 1)
            _flush_ready(force=True)
        finally:
            if pf is not None:
                pf.close()
            writer.close()

        del in_mem_csr, card_bins, src_to_new, stream_target_mask, mem_src_cids, mem_new_cids
        if (frag_counts == 0).any():
            raise RuntimeError(f"{int((frag_counts == 0).sum())} merged precursor(s) have 0 fragments")

        merged["n_fragments"] = frag_counts
        n_out_prec = len(merged)
        is_target_arr = (merged["label"] == "target").to_numpy()
        n_out_targets = int(is_target_arr.sum())
        n_out_decoys = n_out_prec - n_out_targets
        tier_arr = merged["library_tier"].to_numpy()
        emp_target_count = int((is_target_arr & (tier_arr == 0)).sum())
        pred_target_count = int((is_target_arr & (tier_arr == 1)).sum())
        del is_target_arr, tier_arr

        write_engine_parquet(merged, args.out_precursors)
        del merged, frag_counts
        gc.collect()
        pa.default_memory_pool().release_unused()

        if needs_sort:
            total_frags = sort_fragments_by_candidate(out_frag_tmp, tmp_dir=work_dir)
        else:
            total_frags = written_frags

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
        post_df = read_parquet_df(args.out_precursors, columns=["label", "library_tier"])
        n_out_prec = len(post_df)
        is_target_arr = (post_df["label"] == "target").to_numpy()
        n_out_targets = int(is_target_arr.sum())
        n_out_decoys = n_out_prec - n_out_targets
        tier_arr = post_df["library_tier"].to_numpy()
        emp_target_count = int((is_target_arr & (tier_arr == 0)).sum())
        pred_target_count = int((is_target_arr & (tier_arr == 1)).sum())
        del post_df, is_target_arr, tier_arr
        total_frags = int(remap_summary["fragments_out"])

    warnings_list = [FDR_WARNING, RT_WARNING] if emp_target_count > 0 else []
    _emit_warnings(warnings_list)

    summary = {
        "empirical_targets_in": int(n_emp_targets_in),
        "predicted_targets_in": int(n_pred_targets_in),
        "has_decoys": bool(has_decoys),
        "shared_admitted": int(n_shared_admitted),
        "empirical_only_candidates": int(len(emp_only_rows)),
        "empirical_only_kept": int(len(kept_emp_only_records)),
        "rejected_report_q": int(n_rejected_report),
        "rejected_min_fragments": int(n_rejected_min_frags),
        "rejected_pred_cosine": int(n_rejected_cosine),
        "dropped_empirical_only_collision": int(dropped_emp_only_collision),
        "dropped_predicted_collision": int(len(dropped_colliding_pred)),
        "out_precursors": int(n_out_prec),
        "out_targets": int(n_out_targets),
        "out_decoys": int(n_out_decoys),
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
    ap.add_argument("--threads", type=int, default=_default_threads())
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
