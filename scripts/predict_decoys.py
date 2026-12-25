"""Give the reverse decoys of an imported DIA-NN library DIA-NN-predicted spectra.

`make_reverse_decoys.py` builds each decoy as its target's reversed sequence and COPIES the
target's fragment intensities ion for ion onto the reversed b/y series. A copied pattern is
not what a predictor would produce for that sequence, so the classifier learns to separate
decoys from real signal by spectral shape alone, and the reported FDR goes optimistic. On the
ProteoBench Astral entrapment module (FDRBench paired entrapment, three HeLa runs) copied
decoys gave a paired entrapment FDP of 1.68% at a reported precursor q of 1%; the same
decoys with DIA-NN-predicted spectra gave 0.85% (valid at every q cut) and more precursors at
a matched FDP. This tool keeps the decoy sequences, their pairing, precursor m/z and iRT,
and replaces only the decoy fragments with DIA-NN's prediction for those sequences. It is
the default step for an imported library since 2026-10-09.

A decoy's 1/K0 follows its iRT: when the library carries `predicted_im`, each decoy keeps
the value `make_reverse_decoys.py` copied from its target, null included, and a 1/K0 the
prediction may carry for the decoy sequence is not used. The decoy then shares its
target's mobility window as it shares its retention-time window (docs/06).

  python predict_decoys.py build <in_prec> <in_frag> <out_prec> <out_frag> --diann <diann>
        [--threads N] [--work DIR] [--keep-unimod 4,35,...] [--diann-arg ARG ...]
        [--diann-mod UniMod:<id>,<mass> ...]
      the whole chain: write the decoys as a DIA-NN library TSV, let DIA-NN predict them,
      re-export the prediction as Parquet when DIA-NN writes a .speclib, import it with
      import_diann_lib.py, and merge. <in_*> is make_reverse_decoys.py's output.

      Both DIA-NN runs declare every modification the decoys carry (`--mod UniMod:<id>,<mass>`,
      masses from the modification catalogue). DIA-NN knows only a few modifications by itself
      (UniMod 4, 35 and 21 among them); for any other, methyl (UniMod:34) or trimethyl
      (UniMod:37) for example, it refuses to predict ("cannot generate a predicted library
      without knowing the modification masses") and its re-export then saves 0 precursors.
      A `--diann-mod` value is declared as well, before the derived ones, and wins for its
      accession. Without `--keep-unimod`, the importer keeps the accessions the decoys carry.
  python predict_decoys.py tsv <in_prec> <in_frag> <out.tsv>
  python predict_decoys.py merge <in_prec> <in_frag> <pred_prec> <pred_frag> <out_prec> <out_frag>
      the two halves, for a DIA-NN run made by hand (`diann --lib out.tsv --predictor
      --gen-spec-lib --out-lib X`, then import_diann_lib.py on X's Parquet).

Only reverse-sequence decoys are accepted: a shift decoy carries its
target's own sequence, so predicting it would return the target's spectrum. A decoy DIA-NN
does not predict is dropped together with its target, so the populations stay paired. The
merge streams both fragment tables one parquet row group at a time; resident memory is the
two precursor tables plus one row group.
"""
import argparse
import gc
import glob
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _lib_io import (NTERM, WRITE_ROW_GROUP, atomic_output, embed_annotations,  # noqa: E402
                    narrow_table, retire_side_table, sort_fragments_by_candidate,
                    strip_decoy, stripped, write_engine_parquet)
from _unimod import MASS_BY_NAME, MODIFICATIONS, NAME_BY_UNIMOD  # noqa: E402

TO_UNIMOD = {name: uid for name, uid, _ in MODIFICATIONS}
MODS = re.compile(r"\[([^\]]+)\]")


def to_diann(pform):
    """MuMDIA peptidoform (ProForma names) -> DIA-NN modified sequence (UniMod ids).

    DIA-NN writes an N-terminal modification before the first residue without a dash
    (`(UniMod:1)PEPK`), so the ProForma group `[Acetyl]-` becomes `[UniMod:1]` there.
    """
    s = strip_decoy(pform)
    lead = ""
    m = NTERM.match(s)
    if m:
        lead = f"[UniMod:{TO_UNIMOD[m.group(1)]}]"
        s = s[m.end():]
    return "_" + lead + MODS.sub(lambda m: f"[UniMod:{TO_UNIMOD[m.group(1)]}]", s) + "_"


def load_precursors(path):
    p = pd.read_parquet(path)
    for col in ("candidate_id", "peptidoform_id", "peptidoform", "charge", "label"):
        if col not in p.columns:
            sys.exit(f"{path}: missing column {col!r}")
    return p


def pairs(prec):
    """Decoy rows with their target's peptidoform, paired on (peptidoform_id, charge)."""
    cols = ["peptidoform_id", "charge", "candidate_id", "peptidoform"]
    is_t = (prec["label"] == "target").to_numpy()
    is_d = (prec["label"] == "decoy").to_numpy()
    t = prec.loc[is_t, cols]
    d = prec.loc[is_d, cols]
    return d.merge(t, on=["peptidoform_id", "charge"], how="left", suffixes=("", "_target"))


def _pack_pair_keys(pfid, charge):
    if (
        len(pfid) == 0
        or (
            int(pfid.min()) >= 0
            and int(pfid.max()) < (1 << 55)
            and int(charge.min()) >= 0
            and int(charge.max()) < 256
        )
    ):
        return (pfid.astype(np.int64) << 8) | charge.astype(np.int64)
    dt = np.dtype([("pfid", np.int64), ("charge", np.int64)])
    out = np.empty(len(pfid), dtype=dt)
    out["pfid"] = pfid
    out["charge"] = charge
    return out


def _pair_and_check_reverse(prec):
    """Return `(d_rows, matched_t_rows)` (int64 indices into `prec`), validating reverse-decoy invariants."""
    is_t = (prec["label"] == "target").to_numpy()
    is_d = (prec["label"] == "decoy").to_numpy()
    t_rows = np.flatnonzero(is_t)
    d_rows = np.flatnonzero(is_d)
    if len(d_rows) == 0:
        return d_rows, np.empty(0, dtype=np.int64)
    pfid = prec["peptidoform_id"].to_numpy(dtype=np.int64)
    charge = prec["charge"].to_numpy(dtype=np.int64)
    t_keys = _pack_pair_keys(pfid[t_rows], charge[t_rows])
    d_keys = _pack_pair_keys(pfid[d_rows], charge[d_rows])
    order = np.argsort(t_keys, kind="mergesort")
    t_keys_s = t_keys[order]
    t_rows_s = t_rows[order]
    del t_keys, order
    pos = np.searchsorted(t_keys_s, d_keys, side="left")
    in_bounds = pos < len(t_keys_s)
    matched = np.zeros(len(d_rows), dtype=bool)
    matched[in_bounds] = t_keys_s[pos[in_bounds]] == d_keys[in_bounds]
    unpaired = int((~matched).sum())
    if unpaired:
        sys.exit(f"{unpaired} decoys have no target with the same (peptidoform_id, charge); "
                 "expected make_reverse_decoys.py output")
    matched_t_rows = t_rows_s[pos]
    del d_keys, t_keys_s, t_rows_s, pos, in_bounds, matched

    # Stream shift-decoy check in 1M-row slices to avoid holding two full string arrays:
    pforms = prec["peptidoform"]
    same = 0
    for start in range(0, len(d_rows), 1_000_000):
        end = min(start + 1_000_000, len(d_rows))
        d_pf = pforms.iloc[d_rows[start:end]].astype(str).str.removeprefix("DECOY_").to_numpy()
        t_pf = pforms.iloc[matched_t_rows[start:end]].astype(str).to_numpy()
        same += int((d_pf == t_pf).sum())
    if same:
        sys.exit(f"{same} decoys carry their target's own sequence (shift decoys?). Predicting "
                 "them would return the target's spectrum; build reverse decoys with "
                 "make_reverse_decoys.py first")
    return d_rows, matched_t_rows


def check_reverse(prec):
    pr = pairs(prec)
    unpaired = int(pr.candidate_id_target.isna().sum())
    if unpaired:
        sys.exit(f"{unpaired} decoys have no target with the same (peptidoform_id, charge); "
                 "expected make_reverse_decoys.py output")
    same = (pr.peptidoform.map(strip_decoy) == pr.peptidoform_target).sum()
    if same:
        sys.exit(f"{same} decoys carry their target's own sequence (shift decoys?). Predicting "
                 "them would return the target's spectrum; build reverse decoys with "
                 "make_reverse_decoys.py first")
    return pr


def tsv(in_prec, in_frag, out):
    need_cols = ("candidate_id", "peptidoform_id", "peptidoform", "charge", "label", "precursor_mz")
    names = set(pq.read_schema(in_prec).names)
    for col in need_cols:
        if col not in names:
            sys.exit(f"{in_prec}: missing column {col!r}")
    prec = pd.read_parquet(in_prec, columns=list(need_cols))
    d_rows, _ = _pair_and_check_reverse(prec)
    dec = prec.loc[d_rows, ["candidate_id", "peptidoform", "charge", "precursor_mz"]].drop_duplicates(
        ["peptidoform", "charge"]
    )
    del prec, d_rows
    gc.collect()
    pa.default_memory_pool().release_unused()

    # DIA-NN wants at least one fragment per entry; it replaces them with its prediction.
    dec_cids = dec["candidate_id"].to_numpy(dtype=np.int64)
    max_dec_cid = int(dec_cids.max()) if len(dec_cids) else -1
    want = np.zeros(max_dec_cid + 1, dtype=bool)
    if len(dec_cids):
        want[dec_cids] = True
    first = np.full(want.size, np.nan, dtype=np.float64)
    remaining = int(want.sum())
    pf = pq.ParquetFile(in_frag)
    try:
        for i in range(pf.metadata.num_row_groups):
            if remaining <= 0:
                break
            rg = pf.read_row_group(i, columns=["candidate_id", "mz"])
            cid = rg.column("candidate_id").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64)
            inside = (cid >= 0) & (cid <= max_dec_cid)
            if not inside.any():
                del rg, cid, inside
                continue
            c_in = cid[inside]
            sel_in = want[c_in] & np.isnan(first[c_in])
            if sel_in.any():
                mz = rg.column("mz").combine_chunks().to_numpy(zero_copy_only=False)[inside][sel_in]
                hit_cids = c_in[sel_in]
                first[hit_cids] = mz
                newly_filled = np.unique(hit_cids[np.isfinite(mz)])
                if newly_filled.size:
                    want[newly_filled] = False
                    remaining -= int(newly_filled.size)
            del rg, cid, inside
    finally:
        pf.close()

    pf_codes, uniq_pfs = pd.factorize(dec["peptidoform"].astype(str), sort=False)
    diann_arr = []
    strip_arr = []
    mod_name_set = set()
    for pf_s in uniq_pfs:
        s = strip_decoy(pf_s)
        if "[" not in s:
            diann_arr.append("_" + s + "_")
            strip_arr.append(s)
        else:
            diann_arr.append(to_diann(pf_s))
            strip_arr.append(stripped(pf_s))
            mod_name_set.update(MODS.findall(s))

    with open(out, "w", buffering=8 * 1024 * 1024) as f:
        f.write("ModifiedPeptide\tStrippedPeptide\tPrecursorCharge\tPrecursorMz\tFragmentMz\t"
                "RelativeIntensity\tFragmentType\tFragmentSeriesNumber\tFragmentCharge\t"
                "ProteinId\tiRT\n")
        charges_arr = dec["charge"].to_numpy()
        pmz_arr = dec["precursor_mz"].to_numpy(dtype=np.float64)
        batch = []
        for idx in range(len(dec_cids)):
            cid = int(dec_cids[idx])
            code = int(pf_codes[idx])
            pmz = float(pmz_arr[idx])
            fv = float(first[cid])
            frag_mz = fv if np.isfinite(fv) else pmz
            batch.append(
                f"{diann_arr[code]}\t{strip_arr[code]}\t{charges_arr[idx]}\t{pmz:.6f}\t"
                f"{frag_mz:.6f}\t1\ty\t1\t1\tDECOYSET\t0\n"
            )
            if len(batch) >= 100_000:
                f.writelines(batch)
                batch.clear()
        if batch:
            f.writelines(batch)

    n_out = len(dec_cids)
    n_uniq_pforms = len(uniq_pfs)
    mod_names = sorted(mod_name_set)
    print(f"tsv: {n_out} decoy precursors -> {out}")
    del dec, dec_cids, want, first, pf_codes, uniq_pfs, diann_arr, strip_arr
    gc.collect()
    pa.default_memory_pool().release_unused()
    return n_uniq_pforms, mod_names


def _add_counts(counts, new_cids):
    if new_cids.size:
        u, c = np.unique(new_cids, return_counts=True)
        counts[u] += c.astype(np.int32, copy=False)


def merge(in_prec, in_frag, pred_prec, pred_frag, out_prec, out_frag):
    prec = load_precursors(in_prec)
    # The protein annotations travel in the precursor table's columns, decoys carrying their
    # targets' values, and are kept with every row below (`_lib_io.embed_annotations`).
    prec, _ = embed_annotations(prec, in_prec)
    d_rows, matched_t_rows = _pair_and_check_reverse(prec)

    pred = pd.read_parquet(pred_prec, columns=["candidate_id", "peptidoform", "charge"])
    max_pred_cid = int(pred["candidate_id"].max()) if len(pred) else -1
    pred_df = pd.DataFrame({
        "pred_id": pred["candidate_id"].to_numpy(dtype=np.int64),
        "key": pred["peptidoform"].astype(str).str.removeprefix("DECOY_"),
        "charge": pred["charge"].to_numpy(dtype=np.int64),
    }).drop_duplicates(["key", "charge"])
    pred_idx = pd.MultiIndex.from_arrays([pred_df["key"], pred_df["charge"]])
    pred_ids_arr = pred_df["pred_id"].to_numpy(dtype=np.int64)
    del pred, pred_df

    d_pred_id = np.full(len(d_rows), -1, dtype=np.int64)
    if len(d_rows) and len(pred_idx):
        pforms = prec["peptidoform"]
        charges = prec["charge"].to_numpy(dtype=np.int64)
        for start in range(0, len(d_rows), 2_000_000):
            end = min(start + 2_000_000, len(d_rows))
            sl = d_rows[start:end]
            q_keys = pforms.iloc[sl].astype(str).str.removeprefix("DECOY_")
            q_idx = pd.MultiIndex.from_arrays([q_keys, charges[sl]])
            pos = pred_idx.get_indexer(q_idx)
            hit = pos >= 0
            if hit.any():
                d_pred_id[start:end][hit] = pred_ids_arr[pos[hit]]
        del pforms, charges
    del pred_idx, pred_ids_arr

    missing = d_pred_id < 0
    n_missing = int(missing.sum())
    n_predicted = int(len(d_rows) - n_missing)
    print(f"merge: {n_predicted} decoys predicted, {n_missing} not predicted "
          f"(dropped with their targets)")

    keep_row_mask = np.ones(len(prec), dtype=bool)
    if n_missing:
        keep_row_mask[d_rows[missing]] = False
        keep_row_mask[matched_t_rows[missing]] = False
    ok_d_old_cid = prec["candidate_id"].to_numpy(dtype=np.int64)[d_rows[~missing]]
    src = d_pred_id[~missing]
    n_dropped_prec = int((~keep_row_mask).sum())
    max_old_cid = int(prec["candidate_id"].max()) if len(prec) else -1
    del d_rows, matched_t_rows, d_pred_id, missing

    keep = prec if n_dropped_prec == 0 else prec.loc[keep_row_mask].reset_index(drop=True)
    del prec, keep_row_mask
    if not keep["precursor_mz"].is_monotonic_increasing:
        keep = keep.sort_values("precursor_mz", kind="mergesort").reset_index(drop=True)

    o2n = np.full(max_old_cid + 1, -1, dtype=np.int64)
    keep_cids = keep["candidate_id"].to_numpy(dtype=np.int64)
    if len(keep_cids):
        o2n[keep_cids] = np.arange(len(keep), dtype=np.int64)
    is_target = np.zeros(o2n.size, dtype=bool)
    t_mask = (keep["label"] == "target").to_numpy()
    if len(keep_cids):
        is_target[keep_cids[t_mask]] = True
    del keep_cids, t_mask

    dst = o2n[ok_d_old_cid]
    del ok_d_old_cid
    # A prediction is normally used by one decoy; two decoys with the same sequence and
    # charge share it, so extra destinations are kept apart and written as copies.
    order = np.argsort(src, kind="mergesort")
    src, dst = src[order], dst[order]
    p2n = np.full(max_pred_cid + 1, -1, dtype=np.int64)
    extra = {}
    if len(src):
        first_of = np.r_[True, src[1:] != src[:-1]]
        p2n[src[first_of]] = dst[first_of]
        for s, d in zip(src[~first_of], dst[~first_of]):
            extra.setdefault(int(s), []).append(int(d))
    del src, dst, order
    extra_keys = np.fromiter(extra, dtype=np.int64) if extra else None
    gc.collect()
    pa.default_memory_pool().release_unused()

    schema = pq.read_schema(in_frag)
    out_schema = narrow_table(schema.empty_table()).schema
    cid_idx_out = out_schema.get_field_index("candidate_id")
    cid_field = out_schema.field(cid_idx_out)
    counts = np.zeros(len(keep), dtype=np.int32)

    def _to_out_schema(part, new_cids):
        cid_arr = pa.array(new_cids.astype(np.uint32, copy=False), cid_field.type)
        if part.schema.names == out_schema.names:
            part = part.set_column(cid_idx_out, cid_field, cid_arr)
        else:
            ci = part.schema.get_field_index("candidate_id")
            part = part.set_column(ci, cid_field, cid_arr).select(out_schema.names)
        if part.schema != out_schema:
            part = narrow_table(part).cast(out_schema)
        return part

    def _iter_target_batches(pf_t):
        for i in range(pf_t.metadata.num_row_groups):
            rg = pf_t.read_row_group(i)
            if rg.num_rows == 0:
                del rg
                continue
            cid = rg.column("candidate_id").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            inside = (cid >= 0) & (cid < is_target.size)
            sel = np.zeros(cid.size, dtype=bool)
            if inside.any():
                sel[inside] = is_target[cid[inside]]
            if not sel.any():
                del rg, cid, inside, sel
                pa.default_memory_pool().release_unused()
                continue
            part = rg if sel.all() else rg.filter(pa.array(sel))
            new_cids = o2n[cid[sel]]
            _add_counts(counts, new_cids)
            part = _to_out_schema(part, new_cids)
            del rg, cid, inside, sel
            yield part, new_cids

    def _iter_decoy_batches(pf_d):
        for i in range(pf_d.metadata.num_row_groups):
            rg = pf_d.read_row_group(i)
            if rg.num_rows == 0:
                del rg
                continue
            cid = rg.column("candidate_id").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            inside = (cid >= 0) & (cid < p2n.size)
            new_all = np.full(cid.size, -1, dtype=np.int64)
            if inside.any():
                new_all[inside] = p2n[cid[inside]]
            sel = new_all >= 0
            if not sel.any():
                del rg, cid, inside, new_all, sel
                pa.default_memory_pool().release_unused()
                continue
            part = rg if sel.all() else rg.filter(pa.array(sel))
            new_cids = new_all[sel]
            _add_counts(counts, new_cids)
            part = _to_out_schema(part, new_cids)
            del rg, cid, inside, new_all, sel
            yield part, new_cids

    n_written = 0
    sorted_ok = True
    with atomic_output(out_frag) as tmp_out_frag:
        with pq.ParquetWriter(tmp_out_frag, out_schema, compression="snappy") as writer:
            with pq.ParquetFile(in_frag) as pf_t, pq.ParquetFile(pred_frag) as pf_d:
                if extra:
                    sorted_ok = False
                    for part, new_cids in _iter_target_batches(pf_t):
                        writer.write_table(part, row_group_size=WRITE_ROW_GROUP)
                        n_written += part.num_rows
                        del part, new_cids
                        pa.default_memory_pool().release_unused()
                    for i in range(pf_d.metadata.num_row_groups):
                        rg = pf_d.read_row_group(i)
                        if rg.num_rows == 0:
                            del rg
                            continue
                        cid = rg.column("candidate_id").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
                        inside = (cid >= 0) & (cid < p2n.size)
                        new_all = np.full(cid.size, -1, dtype=np.int64)
                        if inside.any():
                            new_all[inside] = p2n[cid[inside]]
                        sel = new_all >= 0
                        if sel.any():
                            part = rg if sel.all() else rg.filter(pa.array(sel))
                            new_cids = new_all[sel]
                            _add_counts(counts, new_cids)
                            part = _to_out_schema(part, new_cids)
                            writer.write_table(part, row_group_size=WRITE_ROW_GROUP)
                            n_written += part.num_rows
                            del part, new_cids
                        if extra_keys is not None:
                            hit = np.isin(cid, extra_keys)
                            for j in np.nonzero(hit)[0]:
                                row = rg.slice(int(j), 1)
                                for d in extra[int(cid[j])]:
                                    counts[d] += 1
                                    row2 = _to_out_schema(row, np.array([d], dtype=np.int64))
                                    writer.write_table(row2, row_group_size=WRITE_ROW_GROUP)
                                    n_written += 1
                                    del row2
                                del row
                        del rg, cid, inside, new_all, sel
                        pa.default_memory_pool().release_unused()
                else:
                    pend_tbls = []
                    pend_rows = 0

                    def _flush_pending(force=False):
                        nonlocal pend_rows
                        while pend_tbls and (force or pend_rows >= WRITE_ROW_GROUP):
                            merged = pend_tbls[0] if len(pend_tbls) == 1 else pa.concat_tables(pend_tbls)
                            pend_tbls.clear()
                            pend_rows = 0
                            writer.write_table(merged, row_group_size=WRITE_ROW_GROUP)
                            del merged
                            pa.default_memory_pool().release_unused()

                    def _append_out(tbl):
                        nonlocal pend_rows, n_written
                        m = tbl.num_rows
                        if m == 0:
                            return
                        pend_tbls.append(tbl)
                        pend_rows += m
                        n_written += m
                        if pend_rows >= WRITE_ROW_GROUP:
                            _flush_pending()

                    t_iter = _iter_target_batches(pf_t)
                    d_iter = _iter_decoy_batches(pf_d)
                    t_cur = next(t_iter, None)
                    d_cur = next(d_iter, None)
                    prev_max_cid = None
                    while t_cur is not None and d_cur is not None and sorted_ok:
                        t_tbl, t_cids = t_cur
                        d_tbl, d_cids = d_cur
                        t_mono = t_cids.size <= 1 or not np.any(t_cids[1:] < t_cids[:-1])
                        d_mono = d_cids.size <= 1 or not np.any(d_cids[1:] < d_cids[:-1])
                        if (
                            not t_mono
                            or not d_mono
                            or (
                                prev_max_cid is not None
                                and (int(t_cids[0]) < prev_max_cid or int(d_cids[0]) < prev_max_cid)
                            )
                        ):
                            sorted_ok = False
                            break
                        cut = min(int(t_cids[-1]), int(d_cids[-1]))
                        ti = int(np.searchsorted(t_cids, cut, side="right"))
                        di = int(np.searchsorted(d_cids, cut, side="right"))
                        if ti > 0 and di == 0:
                            _append_out(t_tbl.slice(0, ti))
                        elif di > 0 and ti == 0:
                            _append_out(d_tbl.slice(0, di))
                        elif ti > 0 and di > 0:
                            combined = pa.concat_tables([t_tbl.slice(0, ti), d_tbl.slice(0, di)])
                            comb_cids = np.concatenate([t_cids[:ti], d_cids[:di]])
                            idx_dtype = np.int32 if comb_cids.size <= 0x7FFF_FFFF else np.int64
                            order = np.argsort(comb_cids, kind="stable").astype(idx_dtype, copy=False)
                            _append_out(combined.take(pa.array(order)))
                            del combined, comb_cids, order
                        prev_max_cid = cut
                        t_cur = (t_tbl.slice(ti), t_cids[ti:]) if ti < t_cids.size else next(t_iter, None)
                        d_cur = (d_tbl.slice(di), d_cids[di:]) if di < d_cids.size else next(d_iter, None)

                    for cur, it in ((t_cur, t_iter), (d_cur, d_iter)):
                        while cur is not None:
                            tbl, cids = cur
                            if sorted_ok:
                                if (
                                    (cids.size > 1 and np.any(cids[1:] < cids[:-1]))
                                    or (prev_max_cid is not None and int(cids[0]) < prev_max_cid)
                                ):
                                    sorted_ok = False
                                else:
                                    prev_max_cid = int(cids[-1])
                            _append_out(tbl)
                            cur = next(it, None)
                    _flush_pending(force=True)

        if (counts == 0).any():
            sys.exit(f"{int((counts == 0).sum())} precursors have no fragments after the merge")

    keep["candidate_id"] = np.arange(len(keep), dtype=np.uint32)
    if "n_fragments" in keep.columns:
        keep["n_fragments"] = counts
    n_keep = len(keep)
    n_decoys_out = int((keep["label"] == "decoy").sum())
    write_engine_parquet(keep, out_prec)
    del keep, o2n, is_target, p2n, extra, extra_keys, counts
    gc.collect()
    pa.default_memory_pool().release_unused()
    n = sort_fragments_by_candidate(out_frag) if not sorted_ok else n_written
    # A side table beside the output belongs to another library: this one carries its own.
    retire_side_table(in_prec, out_prec)
    print(f"merge: {n_keep} precursors ({n_decoys_out} decoys), "
          f"{n} fragments, dropped {n_dropped_prec} precursors of unpredicted pairs")


def find_parquet(work, stem):
    for cand in (os.path.join(work, f"{stem}.parquet"),
                 *sorted(glob.glob(os.path.join(work, f"{stem}*.parquet")))):
        if os.path.isfile(cand):
            return cand
    return None


def run(cmd):
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


# What DIA-NN prints when a library carries a modification it was not given the mass of.
NO_MASSES = "cannot generate a predicted library without knowing the modification masses"
UNKNOWN_MODS = re.compile(r"unknown modifications found in the library[^:]*:\s*"
                          r"(UniMod:\d+(?:,\s*UniMod:\d+)*)")


def run_diann(cmd):
    """Run DIA-NN with its output passed through, and return that output.

    DIA-NN reports an undeclared modification as an ERROR line and still exits 0, so its
    output is the only place the failure shows.
    """
    print("$ " + " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         errors="replace")
    lines = []
    for line in p.stdout:
        sys.stdout.write(line)
        lines.append(line)
    sys.stdout.flush()
    if p.wait() != 0:
        raise subprocess.CalledProcessError(p.returncode, cmd)
    return "".join(lines)


def undeclared(output):
    """The accessions DIA-NN names as unknown in its output, in order, without repeats."""
    seen = []
    for m in UNKNOWN_MODS.finditer(output):
        for uid in re.findall(r"UniMod:\d+", m.group(1)):
            if uid not in seen:
                seen.append(uid)
    return seen


def check_diann_output(output, mods):
    """Stop with the reason when DIA-NN could not predict for want of modification masses."""
    if NO_MASSES not in output:
        return
    names = undeclared(output)
    sys.exit(
        "DIA-NN could not predict the decoy spectra: the library carries modification(s) it "
        f"was not given the mass of{': ' + ', '.join(names) if names else ''}. Declared: "
        f"{', '.join(mods) or 'none'}. Declare each with --diann-mod UniMod:<id>,<mass> and "
        "run again.")


def mods_in(pforms):
    """The catalogue names of every modification in these peptidoforms, sorted."""
    names = set()
    for pf in pforms:
        names.update(MODS.findall(strip_decoy(pf)))
    return sorted(names)


def _diann_mods_from_names(names, extra=()):
    """`UniMod:<id>,<mass>` declarations for DIA-NN from already-extracted modification names."""
    out, ids = [], set()
    for d in extra:
        d = d.strip()
        uid, _, mass = d.partition(",")
        try:
            ok = re.fullmatch(r"UniMod:\d+", uid) is not None and float(mass.split(",")[0]) != 0
        except ValueError:
            ok = False
        if not ok:
            sys.exit(f"--diann-mod {d!r}: expected UniMod:<id>,<mass>, e.g. UniMod:34,14.015650")
        if uid not in ids:
            ids.add(uid)
            out.append(d)
    unknown = [n for n in names if n not in TO_UNIMOD]
    if unknown:
        sys.exit(f"modification(s) outside the catalogue (scripts/_unimod.py): {unknown}")
    for uid in sorted({TO_UNIMOD[n] for n in names}):
        key = f"UniMod:{uid}"
        if key not in ids:
            ids.add(key)
            out.append(f"{key},{MASS_BY_NAME[NAME_BY_UNIMOD[uid]]:.6f}")
    return out


def diann_mods(pforms, extra=()):
    """`UniMod:<id>,<mass>` declarations for DIA-NN: `extra` first, then every modification
    the peptidoforms carry, from the catalogue, once per accession.

    A name the catalogue lacks is refused here rather than by DIA-NN, which would only say
    that it cannot predict.
    """
    return _diann_mods_from_names(mods_in(pforms), extra)


def mod_args(mods):
    """`--mod <declaration>` per declaration: declares a modification's mass and nothing else,
    so it neither adds nor removes a peptidoform."""
    return [x for d in mods for x in ("--mod", d)]


def build(a):
    work = a.work or os.path.join(os.path.dirname(os.path.abspath(a.out_prec)), "decoy_prediction")
    os.makedirs(work, exist_ok=True)
    stem = "decoys"
    # A failed or stopped earlier attempt may have left its outputs here, and
    # find_parquet would take them before this run's prediction.
    for old in glob.glob(os.path.join(work, f"{stem}*")):
        if os.path.isfile(old):
            os.remove(old)
    lib_tsv = os.path.join(work, f"{stem}.tsv")
    n_decoy_pforms, decoy_mod_names = tsv(a.in_prec, a.in_frag, lib_tsv)
    mods = _diann_mods_from_names(decoy_mod_names, a.diann_mod)
    keep = a.keep_unimod or ",".join(str(TO_UNIMOD[n]) for n in decoy_mod_names)
    gc.collect()
    pa.default_memory_pool().release_unused()
    print(f"declared to DIA-NN: {', '.join(mods) or 'no modifications'}", flush=True)
    out = run_diann([a.diann, "--lib", lib_tsv, "--predictor", "--gen-spec-lib", "--out-lib",
                     os.path.join(work, stem), "--threads", str(a.threads), *mod_args(mods),
                     *a.diann_arg])
    check_diann_output(out, mods)
    parquet = find_parquet(work, stem)
    if parquet is None:
        speclib = sorted(glob.glob(os.path.join(work, f"{stem}*.speclib")))
        if not speclib:
            sys.exit(f"DIA-NN wrote neither a Parquet nor a .speclib library in {work}")
        parquet = os.path.join(work, f"{stem}.parquet")
        reexport = [a.diann, "--lib", speclib[0], "--gen-spec-lib", "--out-lib", parquet,
                    *mod_args(mods)]
        try:
            run_diann(reexport + ["--threads", str(a.threads)])
        except subprocess.CalledProcessError as e:
            # Seen once on a 5.4M-decoy library: DIA-NN 2.7 died with an access violation
            # right after "Initialising library", and the same command succeeded on retry.
            print(f"re-export failed ({e.returncode}); retrying once with fewer threads", flush=True)
            run_diann(reexport + ["--threads", str(max(1, min(8, a.threads)))])
        if not os.path.isfile(parquet):
            sys.exit(f"the re-export produced no {parquet}; DIA-NN 2.x is needed")
    with pq.ParquetFile(parquet) as _pf:
        if _pf.metadata.num_rows == 0:
            sys.exit(f"DIA-NN predicted no decoy spectra: {parquet} has 0 rows for {n_decoy_pforms} "
                     f"decoy peptidoforms (declared modifications: {', '.join(mods) or 'none'}). "
                     "DIA-NN's output above gives the reason.")
    pp, pfr = os.path.join(work, "pred_precursors.parquet"), os.path.join(work, "pred_fragments.parquet")
    # The decoys' own import writes no annotation columns: the merge keeps the input
    # library's, in which each decoy carries its target's values.
    imp = [sys.executable, os.path.join(HERE, "import_diann_lib.py"), parquet, pp, pfr,
           "--no-annotations"]
    # The decoys carry only what the input library kept, so without an explicit set the
    # import keeps exactly those accessions. The importer's default set would drop every
    # decoy with another modification (methyl, say), and the merge its target with it.
    if keep:
        imp += ["--keep-unimod", keep]
    run(imp)
    merge(a.in_prec, a.in_frag, pp, pfr, a.out_prec, a.out_frag)


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("tsv", "merge"):
        args = sys.argv[2:]
        want = 3 if sys.argv[1] == "tsv" else 6
        if len(args) != want:
            sys.exit(__doc__)
        (tsv if sys.argv[1] == "tsv" else merge)(*args)
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    for name in ("in_prec", "in_frag", "out_prec", "out_frag"):
        b.add_argument(name)
    b.add_argument("--diann", required=True, help="the DIA-NN executable")
    b.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    b.add_argument("--work", help="scratch directory (default: decoy_prediction/ beside out_prec)")
    b.add_argument("--keep-unimod", help="forwarded to import_diann_lib.py")
    b.add_argument("--diann-arg", action="append", default=[],
                   help="extra argument for the DIA-NN prediction run (repeatable)")
    b.add_argument("--diann-mod", action="append", default=[], metavar="UniMod:<id>,<mass>",
                   help="declare a modification to both DIA-NN runs as --mod (repeatable); "
                        "every catalogue modification the decoys carry is declared anyway")
    a = ap.parse_args()
    build(a)


if __name__ == "__main__":
    main()
