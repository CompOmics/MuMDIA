"""Import a DIA-NN predicted TARGET library (fragment-level parquet from
--gen-spec-lib --predictor) into the MuMDIA target-library schema, preserving the
real species-flagged protein identifiers (e.g. ALBU_HUMAN, ..._YEAST, ..._ECOLI)
needed for the ProteoBench species-ratio metric. Emits lib_precursors +
lib_fragments; run make_reverse_decoys.py, then predict_decoys.py build, afterwards to add
the decoy population.

Proteins: `Protein.Names` is used for a precursor when every `;`-separated token is a
UniProt entry name (one word with an underscore, `ALBU_HUMAN`), else `Protein.Ids`. DIA-NN
fills `Protein.Names` only for FASTA headers it parses as UniProt; for any other header,
such as `CON_sp|P02768|ALBU_HUMAN` contaminants or the `REAL_sp|` / `ENTRAP_sp|` proteins of
an entrapment FASTA, it writes the first description word (`Keratin,`) or nothing, which
would merge distinct proteins into one group or leave them UNASSIGNED. The import prints how
many protein entries fell back to their ids.

Protein annotations: the precursor table carries three more columns, `protein_ids`,
`protein_names` and `genes`, which give every precursor the annotation of its `protein`
string: its accessions (`Protein.Ids`, with the accession field of a `db|ACCESSION|ENTRY_NAME`
id), its entry names (the entry names in `Protein.Names`, then those of such ids) and its
genes (`Genes`, without description words), each `;`-separated in first-occurrence order over
every precursor of that string. They are in the library itself, so a search finds them
wherever the two tables are copied (#299); the engine joins them at report time to fill the
last three columns of the TSVs, and `protein` itself, the grouping key, is unchanged.
`--fasta <path>` fills what the library leaves empty (a gene DIA-NN did not parse, a library
without `Genes`) from the FASTA headers: each protein's members and accessions are looked up
as a header's first word, accession or entry name, and a value the library gives is kept.
`--annotations <path>` also writes them as a side table (`protein_annotations.parquet`, one
row per `protein` string) at that path; `--no-annotations` writes no columns (the decoy
prediction's own import). A library with neither `Protein.Ids` nor `Protein.Names` gets none,
and a search on it warns. A `protein_annotations.parquet` beside the output, which an earlier
import wrote for another library, is removed.

Kept modifications, by default: every modification in the engine's catalogue
(`_unimod.py`, matching `rust/mumdia/crates/mumdia-core/src/modifications.json`), so
phospho (`UniMod:21`), protein N-terminal acetylation (`UniMod:1`), and other known
modifications are not silently dropped when `--keep-unimod` is omitted.
`--keep-unimod 4,35,21,...` restricts the kept accessions to an explicit subset instead;
each must be in the catalogue, which also gives the ProForma name. Precursors carrying
any UniMod outside the kept set are dropped with a loud warning naming each accession and
count. A modification DIA-NN writes before the first residue is N-terminal
(`(UniMod:1)PEPK`, protein N-terminal acetylation): it is kept as the ProForma group
`[Acetyl]-PEPK` when its accession is kept, and dropped with the precursor otherwise. The
import prints how many N-terminally modified precursors it kept and dropped.

Ion mobility: the library's 1/K0 (`IM` in a 2.x parquet, `IonMobility` in older exports)
is written as `predicted_im` (float64, V s cm^-2; precursor table version 2), but only when
at least one precursor carries a finite, positive value. Missing, non-finite and
non-positive values are null. A library without such a value, such as one predicted for an
instrument without ion mobility, gets no column and is the version-1 table.

Re-mapping to another FASTA: `--remap-fasta <path>` maps every imported peptide to the
proteins of that FASTA instead of keeping the library's own protein column (#319), with
`remap_library.py`'s rules (substring up to I/L, protein N-terminal groups only at a protein
start, specific to a cleavage rule, `;`-joined header words in FASTA order) and its
annotations from that FASTA's headers; `--remap-enzyme` names the rule (a preset of
`digest.enzyme`, default `trypsin_p`, or `any` for every occurrence) and
`--remap-cleavage-rule K*,R*,!*P` gives a residue-pair rule instead.
A library predicted from one FASTA can so be searched against another (contaminants or
entrapment proteins added, a newer release). `--remap-unmapped drop|keep` (default `drop`)
removes the peptides the FASTA does not contain, or keeps them as UNASSIGNED; the counts are
printed. It replaces `--fasta`, and the two are refused together. `remap_library.py` does the
same on any MuMDIA library, decoys included.

Usage: python import_diann_lib.py <diann_lib.parquet> <out_precursors.parquet> <out_fragments.parquet>
              [--charge-by-basic-residues] [--keep-unimod <id,id,...>] [--fasta <proteins.fasta>]
              [--remap-fasta <proteins.fasta> [--remap-unmapped drop|keep]
               [--remap-enzyme trypsin_p|...|any | --remap-cleavage-rule <rule>]]
              [--annotations <out_annotations.parquet> | --no-annotations]

The library is read one parquet row group at a time, twice: a first pass collects the
precursor table (one row per peptidoform/charge), the fragment counts and the fragment
m/z cardinality, a second pass writes the fragment table batch by batch. Peak memory is
the precursor table plus one row group, not the whole fragment table: a DIA-NN
immunopeptidomics library of 142.7M precursors and 1.69 billion fragment rows (18.7 GB)
imports in tens of GB, where reading it whole into pandas needed about a terabyte.

--charge-by-basic-residues restricts the imported search space to charges a
peptide can physically carry: a precursor is kept only at charge
<= 1 (N-terminus) + (#R + #H + #K), and a b/y fragment only at charge
<= 1 (its N-terminal amine) + (basic residues within that fragment). Precursors
and fragments outside that range are dropped. Off by default (imports DIA-NN's
charges verbatim).
"""
import argparse
import contextlib
import gc
import os
import re
import shutil
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
# The engine rejects `large_string` parquet columns ("column 'peptidoform' is not
# utf8"), and `to_parquet` picks the width itself: pandas 3.x chooses the large
# variant, so this helper silently emitted libraries the engine would not load.
from _lib_io import (ANNOTATION_COLUMNS, BucketPartitioner, FRAGMENT_SCHEMA, MZ_BIN_MAX,
                    SORT_MAX_OPEN_WRITERS, SORT_TARGET_BUCKET_ROWS, _min_signed_int_dtype,
                    _sort_and_stream_bucket, annotate_precursors,
                    annotation_table_from_precursors, annotations_path, atomic_output,
                    complete_from_fasta, fasta_annotations, fasta_index, join_unique, mz_bins,
                    sort_fragments_by_candidate, uniprot_fields, write_engine_parquet,
                    write_protein_annotations)
from _unimod import NAME_BY_UNIMOD


# DIA-NN UniMod accession -> MuMDIA ProForma name, for every catalogue entry, so each
# name exists in the engine's mass table by construction. Replacement is substring-exact
# including the closing ")", so "(UniMod:4)" never matches inside "(UniMod:44)".
_UNIMOD_TO_PROFORMA = {f"(UniMod:{i})": f"[{name}]" for i, name in NAME_BY_UNIMOD.items()}
_UNIMOD_SUB_RE = re.compile(r"\(UniMod:\d+\)")
_UNIMOD_ID_RE = re.compile(r"\(UniMod:(\d+)\)")
_UNKEPT_RE_CACHE = None
_LOSS_KEEP_LIST = ["noloss", "", "none", "nan"]
_LOSS_KEEP_SET = pa.array(_LOSS_KEEP_LIST, pa.string())
_LOSS_KEEP_SET_LARGE = pa.array(_LOSS_KEEP_LIST, pa.large_string())
_BY_KEEP_LIST = ["b", "y"]
_BY_KEEP_SET = pa.array(_BY_KEEP_LIST, pa.string())
_BY_KEEP_SET_LARGE = pa.array(_BY_KEEP_LIST, pa.large_string())
_ORD_R = ord("R")
_ORD_H = ord("H")
_ORD_K = ord("K")
# UniMod ids kept at import unless `--keep-unimod` restricts them: every modification in
# the engine's catalogue (`_unimod.py`). Keeping only five ids (4, 35, 44, 48, 376) used
# to drop phospho (`UniMod:21`) and acetyl (`UniMod:1`) precursors whenever a caller
# omitted `--keep-unimod`. Any precursor carrying a mod outside the kept set is dropped
# with a warning.
_DEFAULT_KEPT_UNIMOD_IDS = tuple(str(i) for i in NAME_BY_UNIMOD)
_KEPT_UNIMOD_IDS = _DEFAULT_KEPT_UNIMOD_IDS


def _kept_regex():
    """Return cached `(unkept_pattern, kept_ids_frozenset)` matching current `_KEPT_UNIMOD_IDS`."""
    global _UNKEPT_RE_CACHE
    key = tuple(_KEPT_UNIMOD_IDS)
    cached = _UNKEPT_RE_CACHE
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]
    kept_alt = "|".join(f"{i}\\)" for i in key)
    pat = re.compile(rf"\(UniMod:(?!{kept_alt})")
    kept_set = frozenset(key)
    _UNKEPT_RE_CACHE = (key, pat, kept_set)
    return pat, kept_set


def to_proforma(modseq):
    """DIA-NN modified sequence -> ProForma with catalogue names. A leading `(UniMod:N)` is
    the N-terminal group and is written `[Name]-`, so it never reads as a modification of
    the first residue (or of no residue)."""
    s = str(modseq)
    if "(" not in s:
        return s
    lead = ""
    if s.startswith("("):
        close = s.find(")")
        name = _UNIMOD_TO_PROFORMA.get(s[:close + 1]) if close > 0 else None
        if name is not None:
            lead = name + "-"
            s = s[close + 1:]
    if "(" in s:
        s = _UNIMOD_SUB_RE.sub(lambda m: _UNIMOD_TO_PROFORMA.get(m.group(0), m.group(0)), s)
    return lead + s


def parse_kept_ids(value):
    """`--keep-unimod 4,35,21` -> ("4", "35", "21"), refusing an accession the catalogue
    does not name: a kept id without a ProForma name would reach the engine as
    `(UniMod:N)` text, which it cannot parse."""
    ids = tuple(x.strip() for x in str(value).split(",") if x.strip())
    if not ids:
        raise SystemExit("--keep-unimod needs at least one UniMod accession")
    unknown = [i for i in ids if not i.isdigit() or int(i) not in NAME_BY_UNIMOD]
    if unknown:
        raise SystemExit(f"--keep-unimod: not in the modification catalogue: {unknown}")
    return ids


def _basic_csr(uniq_list):
    """Build 1D CSR cumulative R/H/K counts for unique stripped sequences."""
    n_u = len(uniq_list)
    offsets = np.empty(n_u, dtype=np.int64)
    lengths = np.empty(n_u, dtype=np.int32)
    total = 0
    for i, s in enumerate(uniq_list):
        offsets[i] = total
        L = len(s)
        lengths[i] = L
        total += L + 1
    cum_flat = np.zeros(total, dtype=np.int32)
    for i, s in enumerate(uniq_list):
        L = int(lengths[i])
        if L == 0:
            continue
        off = int(offsets[i])
        arr = np.frombuffer(s.encode("ascii"), dtype=np.uint8)
        is_basic = ((arr == _ORD_R) | (arr == _ORD_H) | (arr == _ORD_K)).astype(np.int32)
        np.cumsum(is_basic, out=cum_flat[off + 1:off + L + 1])
    return offsets, lengths, cum_flat


def _basic_from_csr(offsets, lengths, cum_flat, seq_codes, is_b, kv):
    if seq_codes.size == 0:
        return np.empty(0, dtype=np.int32)
    n = lengths[seq_codes].astype(np.int64, copy=False)
    k = np.minimum(np.asarray(kv, dtype=np.int64), n)
    base = offsets[seq_codes]
    b_cnt = cum_flat[base + k]
    y_cnt = cum_flat[base + n] - cum_flat[base + (n - k)]
    return np.where(is_b, b_cnt, y_cnt).astype(np.int32, copy=False)


def _fragment_basic_sites(seq_s, typ_s, k_s):
    """Basic-residue (R/H/K) count inside each b/y fragment's sub-sequence.

    A b-ion of ordinal k spans the first k residues of the stripped sequence; a
    y-ion of ordinal k spans the last k. Cumulative counts are stored in a flat 1D CSR
    array per unique sequence so the whole fragment table is a single vectorized pass.
    """
    if len(seq_s) == 0:
        return np.empty(0, dtype=np.int32)
    seq_codes, uniq_seqs = pd.factorize(seq_s, sort=False)
    offsets, lengths, cum_flat = _basic_csr(uniq_seqs.tolist())
    is_b = np.asarray(typ_s) == "b"
    return _basic_from_csr(offsets, lengths, cum_flat, seq_codes, is_b, k_s)


# Columns read from the DIA-NN table. The optional ones are used when present.
_META_COLS = ["Modified.Sequence", "Stripped.Sequence", "Precursor.Charge", "Precursor.Mz", "RT"]
_FRAG_COLS = ["Product.Mz", "Relative.Intensity", "Fragment.Type", "Fragment.Series.Number",
              "Fragment.Charge"]
_OPTIONAL_COLS = ["Decoy", "Fragment.Loss.Type", "Protein.Names", "Protein.Ids", "IM",
                  "IonMobility"]
# Read in the first pass only, for the protein annotation table.
_ANNOTATION_COLS = ["Genes"]


def _n_term_precursors(df):
    """Distinct (modified sequence, charge) pairs of `df` with a modification before the
    first residue."""
    seq = df["Modified.Sequence"].astype(str)
    lead = df[seq.str.startswith("(")]
    return set(zip(lead["Modified.Sequence"].astype(str), lead["Precursor.Charge"].astype(int)))


def _unique_pair_count(seq_codes, charge_arr, uniq_seqs):
    n = seq_codes.size
    if n == 0:
        return 0
    if (
        int(charge_arr.min()) >= 0
        and int(charge_arr.max()) < 256
        and len(uniq_seqs) < (1 << 55)
    ):
        pk = (seq_codes.astype(np.int64) << 8) | charge_arr.astype(np.int64)
        return int(np.unique(pk).size)
    return int(pd.DataFrame({"s": seq_codes, "z": charge_arr}).drop_duplicates().shape[0])


def _str_col_isin_lower(col, val_set, val_set_large, fallback_list):
    dt = col.type
    if pa.types.is_string(dt):
        return pc.fill_null(pc.is_in(pc.utf8_lower(col), value_set=val_set), False)
    if pa.types.is_large_string(dt):
        return pc.fill_null(pc.is_in(pc.utf8_lower(col), value_set=val_set_large), False)
    if pa.types.is_dictionary(dt) and (
        pa.types.is_string(dt.value_type) or pa.types.is_large_string(dt.value_type)
    ):
        vs = val_set if pa.types.is_string(dt.value_type) else val_set_large
        col_c = col.combine_chunks()
        d_ok = pc.fill_null(pc.is_in(pc.utf8_lower(col_c.dictionary), value_set=vs), False)
        return pc.fill_null(pc.take(d_ok, col_c.indices), False)
    return pa.array(
        col.to_pandas(use_threads=False).astype(str).str.lower().isin(fallback_list).to_numpy(dtype=bool, na_value=False)
    )


def _record_n_term(n_term, seq_codes, uniq_seqs, charge_arr, uniq_has_lead, uniq_unkept, kept_ids_set):
    need_dropped = uniq_unkept.any() and "dropped" in n_term
    if not (uniq_has_lead.any() or need_dropped):
        return
    row_sel = (uniq_has_lead[seq_codes] | uniq_unkept[seq_codes]) if need_dropped else uniq_has_lead[seq_codes]
    if not row_sel.any():
        return
    sub_sc = seq_codes[row_sel]
    sub_z = charge_arr[row_sel]
    if (
        int(sub_z.min()) >= 0
        and int(sub_z.max()) < 256
        and len(uniq_seqs) < (1 << 55)
    ):
        pk = np.unique((sub_sc.astype(np.int64) << 8) | sub_z.astype(np.int64))
        u_sc = pk >> 8
        u_z = pk & 0xFF
    else:
        pairs_df = pd.DataFrame({"s": sub_sc, "z": sub_z}).drop_duplicates()
        u_sc = pairs_df["s"].to_numpy()
        u_z = pairs_df["z"].to_numpy()
    dropped_dict = n_term.get("dropped") if need_dropped else None
    for sc_v, z_v in zip(u_sc.tolist(), u_z.tolist()):
        s_v = uniq_seqs[sc_v]
        if uniq_has_lead[sc_v]:
            pair = (s_v, int(z_v))
            n_term["seen"].add(pair)
            if not uniq_unkept[sc_v]:
                n_term["kept"].add(pair)
        if dropped_dict is not None and uniq_unkept[sc_v]:
            for uid in set(_UNIMOD_ID_RE.findall(s_v)) - kept_ids_set:
                dropped_dict[uid] = dropped_dict.get(uid, 0) + 1


def _filter_arrow_batch(tbl, charge_by_basic, n_term=None):
    """Arrow C++ row filter matching `_filter_rows`.

    Returns `(tbl_filtered, seq_codes, uniq_seqs, charge_arr, dropped_prec_frag)`.
    """
    if tbl.num_rows == 0:
        return tbl, np.empty(0, dtype=np.int64), [], np.empty(0, dtype=np.int32), (0, 0)
    names = tbl.column_names
    mask = None
    if "Decoy" in names:
        dcol = tbl.column("Decoy")
        dt = dcol.type
        if dcol.null_count == 0 and pa.types.is_integer(dt):
            mask = pc.equal(dcol, 0)
        elif dcol.null_count == 0 and pa.types.is_boolean(dt):
            mask = pc.invert(dcol)
        else:
            mask = pa.array(dcol.to_pandas(use_threads=False).astype(int).to_numpy() == 0)
    if "Fragment.Loss.Type" in names:
        m_loss = _str_col_isin_lower(
            tbl.column("Fragment.Loss.Type"), _LOSS_KEEP_SET, _LOSS_KEEP_SET_LARGE, _LOSS_KEEP_LIST
        )
        mask = m_loss if mask is None else pc.and_kleene(mask, m_loss)
    m_typ = _str_col_isin_lower(
        tbl.column("Fragment.Type"), _BY_KEEP_SET, _BY_KEEP_SET_LARGE, _BY_KEEP_LIST
    )
    mask = m_typ if mask is None else pc.and_kleene(mask, m_typ)
    if not bool(pc.all(mask).as_py()):
        tbl = tbl.filter(mask)
    if tbl.num_rows == 0:
        return tbl, np.empty(0, dtype=np.int64), [], np.empty(0, dtype=np.int32), (0, 0)

    ms_col = tbl.column("Modified.Sequence").combine_chunks()
    if ms_col.null_count == 0 and (
        pa.types.is_string(ms_col.type)
        or pa.types.is_large_string(ms_col.type)
        or (
            pa.types.is_dictionary(ms_col.type)
            and (
                pa.types.is_string(ms_col.type.value_type)
                or pa.types.is_large_string(ms_col.type.value_type)
            )
        )
    ):
        if pa.types.is_dictionary(ms_col.type):
            dict_arr = ms_col
            seq_codes = dict_arr.indices.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            uniq_seqs = [str(s) for s in dict_arr.dictionary.to_pylist()]
        else:
            dict_arr = pc.dictionary_encode(ms_col)
            seq_codes = dict_arr.indices.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            uniq_seqs = dict_arr.dictionary.to_pylist()
    else:
        seq_codes, uniq_idx = pd.factorize(ms_col.to_pandas(use_threads=False).astype(str), sort=False)
        uniq_seqs = uniq_idx.tolist()

    unkept_re, kept_ids_set = _kept_regex()
    n_u = len(uniq_seqs)
    uniq_unkept = np.zeros(n_u, dtype=bool)
    uniq_has_lead = np.zeros(n_u, dtype=bool)
    for i, s in enumerate(uniq_seqs):
        if "(" in s:
            if s.startswith("("):
                uniq_has_lead[i] = True
            if unkept_re.search(s) is not None:
                uniq_unkept[i] = True

    charge_arr = (
        tbl.column("Precursor.Charge")
        .combine_chunks()
        .to_numpy(zero_copy_only=False)
        .astype(np.int32, copy=False)
    )
    if n_term is not None:
        _record_n_term(n_term, seq_codes, uniq_seqs, charge_arr, uniq_has_lead, uniq_unkept, kept_ids_set)
    if uniq_unkept.any():
        keep_mod = ~uniq_unkept[seq_codes]
        if not keep_mod.any():
            return tbl.slice(0, 0), np.empty(0, dtype=np.int64), uniq_seqs, np.empty(0, dtype=np.int32), (0, 0)
        if not keep_mod.all():
            tbl = tbl.filter(pa.array(keep_mod))
            seq_codes = seq_codes[keep_mod]
            charge_arr = charge_arr[keep_mod]

    dropped = (0, 0)
    if charge_by_basic and tbl.num_rows > 0:
        n0_prec = _unique_pair_count(seq_codes, charge_arr, uniq_seqs)
        n0_frag = tbl.num_rows
        ss_col = tbl.column("Stripped.Sequence").combine_chunks()
        if ss_col.null_count == 0 and (
            pa.types.is_string(ss_col.type) or pa.types.is_large_string(ss_col.type)
        ):
            s_dict = pc.dictionary_encode(ss_col)
            s_sc = s_dict.indices.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            s_uniq = s_dict.dictionary.to_pylist()
        else:
            s_sc, s_uniq_idx = pd.factorize(ss_col.to_pandas(use_threads=False).astype(str), sort=False)
            s_uniq = s_uniq_idx.tolist()
        offsets, lengths, cum_flat = _basic_csr(s_uniq)
        n_basic = cum_flat[offsets[s_sc] + lengths[s_sc]]
        prec_keep = charge_arr.astype(np.int64) <= (1 + n_basic.astype(np.int64))
        if not prec_keep.any():
            return tbl.slice(0, 0), np.empty(0, dtype=np.int64), uniq_seqs, np.empty(0, dtype=np.int32), (n0_prec, n0_frag)
        if not prec_keep.all():
            tbl = tbl.filter(pa.array(prec_keep))
            seq_codes = seq_codes[prec_keep]
            charge_arr = charge_arr[prec_keep]
            s_sc = s_sc[prec_keep]
        ft_col = tbl.column("Fragment.Type")
        if pa.types.is_string(ft_col.type) or pa.types.is_large_string(ft_col.type):
            is_b = pc.fill_null(pc.equal(pc.utf8_lower(ft_col), "b"), False).combine_chunks().to_numpy(zero_copy_only=False)
        else:
            is_b = (ft_col.to_pandas(use_threads=False).astype(str).str.lower() == "b").to_numpy()
        kv = tbl.column("Fragment.Series.Number").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        frag_basic = _basic_from_csr(offsets, lengths, cum_flat, s_sc, is_b, kv)
        fc_chk = tbl.column("Fragment.Charge").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        frag_keep = fc_chk <= (1 + frag_basic.astype(np.int64))
        if not frag_keep.all():
            tbl = tbl.filter(pa.array(frag_keep))
            seq_codes = seq_codes[frag_keep]
            charge_arr = charge_arr[frag_keep]
        n1_prec = _unique_pair_count(seq_codes, charge_arr, uniq_seqs)
        dropped = (n0_prec - n1_prec, n0_frag - tbl.num_rows)
    return tbl, seq_codes, uniq_seqs, charge_arr, dropped


def _filter_rows(df, charge_by_basic, n_term=None):
    """The importer's row filter on one batch: targets, b/y no-loss fragments, mapped
    modifications only, and the optional composition-based charge cap. Returns the
    filtered frame and the (precursor, fragment) counts the charge cap removed.

    `n_term`, a dict with sets `seen` and `kept`, collects the N-terminally modified
    precursors before and after the modification filter, for the importer's report; its
    optional `dropped` dict counts, per UniMod accession outside the kept set, the distinct
    (modified sequence, charge) pairs the filter removed for it."""
    if "Decoy" in df.columns:
        df = df[df["Decoy"].astype(int) == 0]
    lt = "Fragment.Loss.Type"
    if lt in df.columns:
        df = df[df[lt].astype(str).str.lower().isin(_LOSS_KEEP_LIST)]
    df = df[df["Fragment.Type"].astype(str).str.lower().isin(_BY_KEEP_LIST)]
    if not len(df):
        return df, (0, 0)

    seq_codes, uniq_idx = pd.factorize(df["Modified.Sequence"].astype(str), sort=False)
    uniq_seqs = uniq_idx.tolist()
    unkept_re, kept_ids_set = _kept_regex()
    n_u = len(uniq_seqs)
    uniq_unkept = np.zeros(n_u, dtype=bool)
    uniq_has_lead = np.zeros(n_u, dtype=bool)
    for i, s in enumerate(uniq_seqs):
        if "(" in s:
            if s.startswith("("):
                uniq_has_lead[i] = True
            if unkept_re.search(s) is not None:
                uniq_unkept[i] = True
    charge_arr = df["Precursor.Charge"].to_numpy(dtype=np.int32, copy=False)
    if n_term is not None:
        _record_n_term(n_term, seq_codes, uniq_seqs, charge_arr, uniq_has_lead, uniq_unkept, kept_ids_set)
    if uniq_unkept.any():
        keep_mod = ~uniq_unkept[seq_codes]
        df = df.loc[keep_mod]
        seq_codes = seq_codes[keep_mod]
        charge_arr = charge_arr[keep_mod]
    dropped = (0, 0)
    if charge_by_basic and len(df):
        n0_prec = _unique_pair_count(seq_codes, charge_arr, uniq_seqs)
        n0_frag = len(df)
        s_sc, s_uniq_idx = pd.factorize(df["Stripped.Sequence"].astype(str), sort=False)
        offsets, lengths, cum_flat = _basic_csr(s_uniq_idx.tolist())
        n_basic = cum_flat[offsets[s_sc] + lengths[s_sc]]
        prec_keep = charge_arr.astype(np.int64) <= (1 + n_basic.astype(np.int64))
        df = df.loc[prec_keep]
        seq_codes = seq_codes[prec_keep]
        charge_arr = charge_arr[prec_keep]
        s_sc = s_sc[prec_keep]
        if len(df):
            is_b = (df["Fragment.Type"].astype(str).str.lower() == "b").to_numpy()
            kv = df["Fragment.Series.Number"].to_numpy(dtype=np.int64, copy=False)
            frag_basic = _basic_from_csr(offsets, lengths, cum_flat, s_sc, is_b, kv)
            frag_keep = df["Fragment.Charge"].to_numpy(dtype=np.int64, copy=False) <= (
                1 + frag_basic.astype(np.int64)
            )
            df = df.loc[frag_keep]
            seq_codes = seq_codes[frag_keep]
            charge_arr = charge_arr[frag_keep]
        n1_prec = _unique_pair_count(seq_codes, charge_arr, uniq_seqs)
        dropped = (n0_prec - n1_prec, n0_frag - len(df))
    return df, dropped


def _is_entry_name(token):
    """True for a UniProt-style entry name (`ALBU_HUMAN`, `K2C1_HUMAN`): one word with an
    underscore and nothing a description would carry. DIA-NN writes such a name in
    `Protein.Names` only for a FASTA header it parses as UniProt; for any other header
    (`CON_sp|...` contaminants, `REAL_sp|...` / `ENTRAP_sp|...` entrapment proteins) the
    cell is empty or the first word of the description (`Keratin,`, `Uncharacterized`)."""
    return bool(token) and "_" in token and not any(c in token for c in " ,|\t")


def _resolve_protein(ids, names):
    """The protein string of one precursor: `Protein.Names` when every `;`-separated token
    is an entry name, else `Protein.Ids` (the same per-protein list, also `;`-separated).

    A description word is not an identifier: written as the protein it merges every
    contaminant named `Keratin,` into one group, and an empty name makes the precursor
    UNASSIGNED although DIA-NN mapped it. The ids keep the proteins apart and still carry
    the species flag of a `db|accession|ENTRY_SPECIES` header."""
    names = "" if names is None else str(names).strip()
    if names and names not in ("nan", "None", "<NA>") and all(
            _is_entry_name(t.strip()) for t in names.split(";")):
        return names
    ids = "" if ids is None else str(ids).strip()
    return ids if ids not in ("nan", "None", "<NA>") else ""


def _resolve_names_only(names):
    """A library without `Protein.Ids`: the names as written (there is nothing to fall
    back to), empty when the cell is."""
    names = "" if names is None else str(names).strip()
    return names if names not in ("nan", "None", "<NA>") else ""


def _protein_strings(df, cache, stats):
    """`_resolve_protein` over the rows of `df`, once per distinct (ids, names) pair.

    `cache` maps a pair to its protein string across row groups; `stats["fallback"]`
    collects the pairs whose names were replaced by the ids, for the import report."""
    has_names = "Protein.Names" in df.columns
    has_ids = "Protein.Ids" in df.columns
    if not has_names and not has_ids:
        return np.full(len(df), "", dtype=object)
    ids = df["Protein.Ids"].astype(str).to_numpy() if has_ids else np.full(len(df), "", object)
    names = (df["Protein.Names"].astype(str).to_numpy() if has_names
             else np.full(len(df), "", object))
    out = np.empty(len(df), dtype=object)
    for i, pair in enumerate(zip(ids, names)):
        got = cache.get(pair)
        if got is None:
            got = _resolve_protein(*pair) if has_ids else _resolve_names_only(pair[1])
            cache[pair] = got
            if has_names and got != pair[1].strip() and got:
                stats["fallback"].add(pair)
        out[i] = got
    return out


def _clean(cell):
    """A protein cell as a string, empty for a missing value."""
    cell = "" if cell is None else str(cell).strip()
    return "" if cell in ("nan", "None", "<NA>") else cell


def _is_gene(token):
    """A gene symbol rather than the description word DIA-NN writes in `Genes` for a
    header it does not parse as UniProt (`Keratin,`)."""
    return bool(token) and not any(c in token for c in " ,|\t")


def _annotation_of(ids, names, genes):
    """(accessions, entry names, genes) of one precursor's protein cells, as token lists."""
    id_tokens = [t.strip() for t in _clean(ids).split(";") if t.strip()]
    parsed = [uniprot_fields(t) for t in id_tokens]
    accessions = [acc for acc, _ in parsed]
    entry_names = [t.strip() for t in _clean(names).split(";") if _is_entry_name(t.strip())]
    entry_names += [name for _, name in parsed if _is_entry_name(name)]
    gene_tokens = [t.strip() for t in _clean(genes).split(";") if _is_gene(t.strip())]
    return accessions, entry_names, gene_tokens


class _Annotations:
    """The protein annotation table, built from the distinct (ids, names, genes) cells of the
    imported precursors in file order: per `protein` string, the union of their tokens in
    first-occurrence order. Two cells meet under one string when the names merge isoforms
    (`ALBU_HUMAN` for `P02768` and for `P02768;P02768-2`)."""

    def __init__(self):
        self.seen = set()
        self.rows = {}

    def add(self, df, proteins):
        cols = [df[c].astype(str).to_numpy() if c in df.columns else np.full(len(df), "", object)
                for c in ("Protein.Ids", "Protein.Names", "Genes")]
        for prot, ids, names, genes in zip(proteins, *cols):
            if not prot or (prot, ids, names, genes) in self.seen:
                continue
            self.seen.add((prot, ids, names, genes))
            acc, nm, gn = _annotation_of(ids, names, genes)
            row = self.rows.setdefault(prot, ([], [], []))
            for into, new in zip(row, (acc, nm, gn)):
                into.extend(t for t in new if t not in into)

    def table(self):
        return {p: {"protein_ids": join_unique(a), "protein_names": join_unique(n),
                    "genes": join_unique(g)}
                for p, (a, n, g) in self.rows.items()}


def _keys(df):
    """The precursor key the whole import is joined on: ProForma peptidoform / charge. Each
    distinct modified sequence is converted once: a precursor's fragment rows repeat it."""
    codes, uniq = pd.factorize(df["Modified.Sequence"].astype(str))
    pf = pd.Series(pd.Index([to_proforma(u) for u in uniq]).take(codes), index=df.index)
    return pf + "/" + df["Precursor.Charge"].astype(str)


def _keys_and_pforms(df):
    """Return `(key_series, pf_series)` for `df`, converting each distinct Modified.Sequence once."""
    codes, uniq = pd.factorize(df["Modified.Sequence"].astype(str), sort=False)
    uniq_pf = pd.Index([to_proforma(u) for u in uniq])
    pf = pd.Series(uniq_pf.take(codes), index=df.index)
    return pf + "/" + df["Precursor.Charge"].astype(str), pf


def main():
    global _KEPT_UNIMOD_IDS
    # Exact flag names only (no abbreviations): an unknown or misspelled flag stops the import
    # instead of being ignored, which silently built another search space.
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    for name in ("inp", "outp", "outf"):
        ap.add_argument(name)
    ap.add_argument("--charge-by-basic-residues", action="store_true")
    ap.add_argument("--no-annotations", action="store_true")
    for flag in ("--keep-unimod", "--annotations", "--fasta", "--remap-fasta", "--remap-enzyme",
                 "--remap-cleavage-rule"):
        ap.add_argument(flag)
    ap.add_argument("--remap-unmapped", choices=("drop", "keep"))
    a = ap.parse_args()
    inp, outp, outf = a.inp, a.outp, a.outf
    charge_by_basic, no_annotations = a.charge_by_basic_residues, a.no_annotations
    out_annotations, fasta, remap_fasta = a.annotations, a.fasta, a.remap_fasta
    remap_unmapped = a.remap_unmapped or "drop"
    if no_annotations and (out_annotations or fasta or remap_fasta):
        raise SystemExit("--no-annotations writes no annotations; it cannot be combined with "
                         "--annotations, --fasta or --remap-fasta")
    if remap_fasta is not None and fasta is not None:
        raise SystemExit("--remap-fasta names the proteins and their annotations from its FASTA; "
                         "it cannot be combined with --fasta")
    for flag, value in (("--remap-unmapped", a.remap_unmapped), ("--remap-enzyme", a.remap_enzyme),
                        ("--remap-cleavage-rule", a.remap_cleavage_rule)):
        if value is not None and remap_fasta is None:
            raise SystemExit(f"{flag} needs --remap-fasta")
    remap_rule = None
    if remap_fasta is not None:
        # Refused here rather than after an import of hours.
        from remap_library import cleavage_rule
        remap_rule = cleavage_rule("trypsin_p" if a.remap_enzyme is None else a.remap_enzyme,
                                   a.remap_cleavage_rule)
    if remap_fasta is not None and not os.path.isfile(remap_fasta):
        raise SystemExit(f"--remap-fasta {remap_fasta}: no such file")
    if a.keep_unimod is not None:
        _KEPT_UNIMOD_IDS = parse_kept_ids(a.keep_unimod)
    if fasta is not None and not os.path.isfile(fasta):
        raise SystemExit(f"--fasta {fasta}: no such file")

    with pq.ParquetFile(inp, pre_buffer=False) as pf:
        present = set(pf.schema_arrow.names)
        missing = [c for c in _META_COLS + _FRAG_COLS if c not in present]
        if missing:
            raise SystemExit(f"{inp}: not a DIA-NN fragment-level library, missing columns {missing}")
        prot_cols = [c for c in ("Protein.Names", "Protein.Ids") if c in present]
        prot_cache, prot_stats = {}, {"fallback": set()}
        im_col = next((c for c in ("IM", "IonMobility") if c in present), None)
        annotate = not no_annotations and bool(prot_cols)
        annotate_pass1 = annotate and remap_fasta is None
        read_cols_1 = (
            [
                "Modified.Sequence",
                "Stripped.Sequence",
                "Precursor.Charge",
                "Precursor.Mz",
                "RT",
                "Product.Mz",
                "Fragment.Type",
            ]
            + (["Fragment.Series.Number", "Fragment.Charge"] if charge_by_basic else [])
            + [c for c in _OPTIONAL_COLS if c in present]
            + ([c for c in _ANNOTATION_COLS if c in present] if annotate_pass1 else [])
        )
        read_cols_2 = (
            ["Modified.Sequence", "Precursor.Charge", *_FRAG_COLS]
            + (["Stripped.Sequence"] if charge_by_basic else [])
            + [c for c in ("Decoy", "Fragment.Loss.Type") if c in present]
        )
        annotations = _Annotations()

        # ---- pass 1: precursor table, fragment counts, fragment m/z cardinality ----
        # A precursor's fragments are contiguous in a DIA-NN table, so each row group
        # contributes a handful of precursors that are new and at most one that continues
        # from the previous group; the frames are concatenated in file order and deduplicated
        # keeping the first occurrence, which is exactly what a whole-table
        # `drop_duplicates` would have kept.
        prec_parts = []
        card = np.zeros(MZ_BIN_MAX, dtype=np.int64)
        dropped_prec = dropped_frag = 0
        n_term = {"seen": set(), "kept": set(), "dropped": {}}
        n_frag_total = 0
        # The last precursor of a row group can continue into the next one; its (bin) set is
        # carried over so a bin seen on both sides of the boundary is counted once, exactly as a
        # whole-table `nunique` would count it.
        carry_key, carry_bins = None, set()
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=read_cols_1, use_threads=False)
            tbl, seq_codes, uniq_seqs, charge_arr, (dp, dfr) = _filter_arrow_batch(
                tbl, charge_by_basic, n_term
            )
            dropped_prec += dp
            dropped_frag += dfr
            if tbl.num_rows == 0:
                del tbl, seq_codes, uniq_seqs, charge_arr
                pa.default_memory_pool().release_unused()
                continue
            n_frag_total += tbl.num_rows
            can_pack_rg = (
                charge_arr.size == 0
                or (
                    int(charge_arr.min()) >= 0
                    and int(charge_arr.max()) < 256
                    and len(uniq_seqs) < (1 << 55)
                )
            )
            if can_pack_rg:
                pair_k = (seq_codes.astype(np.int64) << 8) | charge_arr.astype(np.int64)
                k_codes, k_uniq_packed = pd.factorize(pair_k, sort=False)
                first_sc = k_uniq_packed >> 8
                first_chg = k_uniq_packed & 0xFF
                n_k = len(k_uniq_packed)
                k_uniq_tuples = None
                del pair_k
            else:
                pair_tuples = [(uniq_seqs[int(sc)], int(z)) for sc, z in zip(seq_codes, charge_arr)]
                k_codes, k_uniq_tuples = pd.factorize(pd.Series(pair_tuples, dtype=object), sort=False)
                n_k = len(k_uniq_tuples)
                first_sc = None
                first_chg = None
                k_uniq_packed = None
                del pair_tuples
            rg_nfrag = np.bincount(k_codes, minlength=n_k).astype(np.int32)
            first_mask = ~pd.Series(k_codes).duplicated().to_numpy()
            first_df = tbl.filter(pa.array(first_mask)).to_pandas(use_threads=False)
            proteins = _protein_strings(first_df, prot_cache, prot_stats)
            if annotate_pass1:
                annotations.add(first_df, proteins)
            raw_modseq_u = (
                [uniq_seqs[int(i)] for i in first_sc.tolist()]
                if can_pack_rg
                else [t[0] for t in k_uniq_tuples]
            )
            part_dict = {
                "raw_modseq": raw_modseq_u,
                "Stripped.Sequence": first_df["Stripped.Sequence"].astype(str).to_numpy(),
                "Precursor.Charge": first_df["Precursor.Charge"].astype(np.int32).to_numpy(),
                "Precursor.Mz": first_df["Precursor.Mz"].astype(np.float64).to_numpy(),
                "RT": first_df["RT"].astype(np.float32).to_numpy(),
                "protein_str": proteins,
                "n_fragments": rg_nfrag,
            }
            if im_col:
                part_dict["IM"] = first_df[im_col].astype(np.float64).to_numpy()
            prec_parts.append(pd.DataFrame(part_dict))
            # Fragment cardinality: how many distinct library precursors share each fragment
            # m/z (0.01 Da bin). Packed uint64 dedup since MZ_BIN_MAX = 1_000_000 < (1 << 20).
            bins = mz_bins(tbl.column("Product.Mz").combine_chunks().to_numpy(zero_copy_only=False))
            packed = (k_codes.astype(np.uint64) << np.uint64(20)) | bins.astype(np.uint64)
            uniq_packed = np.unique(packed)
            u_kc = uniq_packed >> np.uint64(20)
            u_b = (uniq_packed & np.uint64((1 << 20) - 1)).astype(np.int64, copy=False)
            carry_code = None
            if carry_key is not None:
                if can_pack_rg:
                    try:
                        sc_c = uniq_seqs.index(carry_key[0])
                        if 0 <= carry_key[1] < 256:
                            c_pk = (sc_c << 8) | carry_key[1]
                            hit_c = np.flatnonzero(k_uniq_packed == c_pk)
                            if hit_c.size:
                                carry_code = int(hit_c[0])
                    except ValueError:
                        pass
                else:
                    try:
                        carry_code = list(k_uniq_tuples).index(carry_key)
                    except ValueError:
                        pass
            if carry_code is not None and carry_bins:
                seen_before = (u_kc == np.uint64(carry_code)) & np.isin(
                    u_b, np.fromiter(carry_bins, dtype=np.int64)
                )
                u_kc = u_kc[~seen_before]
                u_b = u_b[~seen_before]
            if u_b.size:
                card += np.bincount(u_b, minlength=MZ_BIN_MAX)
            last_code = int(k_codes[-1])
            if can_pack_rg:
                last = (uniq_seqs[int(first_sc[last_code])], int(first_chg[last_code]))
            else:
                last = k_uniq_tuples[last_code]
            last_bins = set(u_b[u_kc == np.uint64(last_code)].tolist())
            if last == carry_key:
                carry_bins |= last_bins
            else:
                carry_key, carry_bins = last, last_bins
            del tbl, seq_codes, uniq_seqs, charge_arr, first_df, k_codes, k_uniq_packed
            del k_uniq_tuples, first_sc, first_chg, rg_nfrag, first_mask, raw_modseq_u
            del proteins, part_dict, bins, packed, uniq_packed, u_kc, u_b
            pa.default_memory_pool().release_unused()

        if n_term["dropped"]:
            # Said out loud: a library with uncatalogued modifications or a narrow `--keep-unimod`
            # otherwise loses those precursors silently.
            by_count = sorted(n_term["dropped"].items(), key=lambda kv: (-kv[1], int(kv[0])))
            kept_desc = (f"all {len(_KEPT_UNIMOD_IDS)} catalogue accessions"
                         if _KEPT_UNIMOD_IDS == _DEFAULT_KEPT_UNIMOD_IDS
                         else ",".join(_KEPT_UNIMOD_IDS))
            in_cat = [u for u, _ in by_count if int(u) in NAME_BY_UNIMOD]
            out_cat = [u for u, _ in by_count if int(u) not in NAME_BY_UNIMOD]
            hints = []
            if in_cat:
                hints.append("Keep catalogue accession(s) with --keep-unimod "
                             + ",".join(list(_KEPT_UNIMOD_IDS) + in_cat))
            if out_cat:
                hints.append("Not in the modification catalogue (scripts/_unimod.py): "
                             + ", ".join(f"UniMod:{u}" for u in out_cat))
            print("WARNING: dropped target precursors carrying a modification outside the kept "
                  f"set ({kept_desc}), counted per accession (a precursor split "
                  "across two row groups counts twice): "
                  + ", ".join(f"UniMod:{u} {NAME_BY_UNIMOD.get(int(u), '?')} x{c}"
                              for u, c in by_count)
                  + (". " + "; ".join(hints) if hints else ""), flush=True)
        if n_term["seen"]:
            n_kept = len(n_term["kept"])
            n_drop = len(n_term["seen"]) - n_kept
            print(f"N-terminal modifications: kept {n_kept} and dropped {n_drop} target "
                  f"precursor(s) with a modification before the first residue (kept only when "
                  f"its UniMod accession is kept: --keep-unimod)")
        if charge_by_basic:
            print(
                f"charge-by-basic-residues: dropped {dropped_prec} precursor(s) and "
                f"{dropped_frag} fragment row(s)"
            )
        del n_term
        if not prec_parts:
            raise SystemExit(f"{inp}: no target b/y fragment rows survived the filters")

        keys = pd.concat(prec_parts, ignore_index=True)
        del prec_parts
        gc.collect()
        raw_codes_all, uniq_raw_idx = pd.factorize(keys["raw_modseq"], sort=False)
        uniq_raw_all = uniq_raw_idx.tolist()
        del uniq_raw_idx
        uniq_pf_all = [to_proforma(u) for u in uniq_raw_all]
        pf_injective = len(set(uniq_pf_all)) == len(uniq_pf_all)
        chg_all = keys["Precursor.Charge"].to_numpy(dtype=np.int64)
        can_pack_all = (
            len(keys) == 0
            or (
                int(chg_all.min()) >= 0
                and int(chg_all.max()) < 256
                and len(uniq_raw_all) < (1 << 55)
            )
        )
        if pf_injective:
            if can_pack_all:
                pk_all = (raw_codes_all.astype(np.int64) << 8) | chg_all
                dup_any = pd.Series(pk_all).duplicated(keep=False).to_numpy()
                if dup_any.any():
                    dup_s = pd.DataFrame(
                        {"pk": pk_all[dup_any], "n": keys["n_fragments"].to_numpy()[dup_any]}
                    )
                    dup_sums = dup_s.groupby("pk", sort=False)["n"].sum()
                    first_keep = ~pd.Series(pk_all).duplicated(keep="first").to_numpy()
                    keys = keys.loc[first_keep].reset_index(drop=True)
                    raw_codes_all = raw_codes_all[first_keep]
                    pk_kept = pk_all[first_keep]
                    upd = pd.Series(pk_kept).map(dup_sums)
                    has_upd = upd.notna().to_numpy()
                    keys.loc[has_upd, "n_fragments"] = upd.loc[has_upd].astype(np.int32).to_numpy()
                    del dup_s, dup_sums, first_keep, pk_kept, upd, has_upd
                del pk_all
            else:
                grp_cols = ["raw_modseq", "Precursor.Charge"]
                dup_any = keys.duplicated(grp_cols, keep=False).to_numpy()
                if dup_any.any():
                    dup_sums = keys.loc[dup_any].groupby(grp_cols, sort=False)["n_fragments"].sum()
                    first_keep = ~keys.duplicated(grp_cols, keep="first").to_numpy()
                    keys = keys.loc[first_keep].reset_index(drop=True)
                    raw_codes_all = raw_codes_all[first_keep]
                    idx_keys = pd.MultiIndex.from_frame(keys[grp_cols])
                    upd = idx_keys.map(dup_sums)
                    has_upd = pd.notna(upd)
                    keys.loc[has_upd, "n_fragments"] = np.asarray(upd[has_upd], dtype=np.int32)
                    del dup_sums, first_keep, idx_keys, upd, has_upd
            del dup_any
        else:
            pf_all = pd.Series(pd.Index(uniq_pf_all).take(raw_codes_all), index=keys.index)
            keys["_pf_key"] = pf_all + "/" + keys["Precursor.Charge"].astype(str)
            dup_any = keys["_pf_key"].duplicated(keep=False)
            if dup_any.any():
                dup_sums = keys.loc[dup_any].groupby("_pf_key", sort=False)["n_fragments"].sum()
                first_keep = ~keys["_pf_key"].duplicated(keep="first")
                first_keep_arr = first_keep.to_numpy()
                keys = keys.loc[first_keep].reset_index(drop=True)
                raw_codes_all = raw_codes_all[first_keep_arr]
                upd = keys["_pf_key"].map(dup_sums)
                has_upd = upd.notna()
                keys.loc[has_upd, "n_fragments"] = upd.loc[has_upd].astype(np.int32)
                del dup_sums, first_keep, first_keep_arr, upd, has_upd
            del dup_any, pf_all
        del chg_all

        if prot_stats["fallback"]:
            fb = prot_stats["fallback"]
            n_rows = int(keys["protein_str"].isin({_resolve_protein(*p) for p in fb}).sum())
            example = sorted(fb)[0]
            print(f"protein: {len(fb)} protein entr(ies) without a UniProt entry name in "
                  f"Protein.Names, e.g. {example[1]!r} for {example[0]!r}, are written as their "
                  f"Protein.Ids ({n_rows} precursors)")
        del prot_cache, prot_stats
        # DIA-NN leaves the protein empty for peptides it did not map to the FASTA, the
        # Biognosys iRT-kit standards above all (LGGNEQVTR, GTFIIDPGGVIR, ...). The engine
        # refuses a library with an empty required string, because an empty protein would
        # silently merge every such peptide into one anonymous protein group. Name that
        # group explicitly instead, so the peptides stay searchable and visibly unassigned.
        unassigned = keys["protein_str"].str.strip().isin(["", "nan", "None", "<NA>"])
        if unassigned.any():
            keys.loc[unassigned, "protein_str"] = "UNASSIGNED"
            src = " or ".join(prot_cols) if prot_cols else "the library (no protein column)"
            print(f"protein: {int(unassigned.sum())} precursors had no protein in {src}; "
                  f"written as UNASSIGNED (typically the iRT-kit standards)")
        del unassigned

        # Sort precursors by m/z before assigning candidate_id, so the emitted library
        # is monotonic in precursor_mz (the fragment index's candidate_range assumes
        # this). The decoy builder re-sorts too, but this makes a direct target-only
        # import index-valid on its own. mergesort = stable for reproducibility.
        if not keys["Precursor.Mz"].is_monotonic_increasing:
            sort_ord = np.argsort(keys["Precursor.Mz"].to_numpy(dtype=np.float64), kind="mergesort")
            keys = keys.iloc[sort_ord].reset_index(drop=True)
            raw_codes_all = raw_codes_all[sort_ord]
            del sort_ord

        # Transform `keys` in place into `prec` via `pop(...)` so both never live simultaneously.
        n_prec = len(keys)
        keys.pop("raw_modseq")
        pf_fallback_key = keys.pop("_pf_key") if not pf_injective else None
        stripped_col = keys.pop("Stripped.Sequence")
        base_peptide_id = pd.factorize(stripped_col)[0].astype(np.uint32)
        del stripped_col
        cid_arr = np.arange(n_prec, dtype=np.uint32)
        if pf_injective:
            pf_col = pd.Categorical.from_codes(
                raw_codes_all.astype(_min_signed_int_dtype(len(uniq_pf_all)), copy=False),
                categories=uniq_pf_all,
            )
        else:
            pf_col = pd.Index(uniq_pf_all).take(raw_codes_all)
        del uniq_pf_all
        chg_col = keys.pop("Precursor.Charge").astype(np.int32)
        chg_for_lookup = chg_col.to_numpy(dtype=np.int64)
        mz_col = keys.pop("Precursor.Mz").astype(np.float64)
        rt_col = keys.pop("RT").astype(np.float32)
        prot_col = keys.pop("protein_str")
        nfrag_col = keys.pop("n_fragments").astype(np.int32)
        im_raw = keys.pop("IM") if im_col else None
        del keys

        prec = pd.DataFrame({
            "candidate_id": cid_arr,
            "peptidoform_id": cid_arr,
            "base_peptide_id": base_peptide_id,
            "peptidoform": pf_col,
            "charge": chg_col,
            "precursor_mz": mz_col,
            "predicted_irt": rt_col,
            "label": pd.Categorical.from_codes(np.zeros(n_prec, dtype=np.int8), categories=["target"]),
            "protein": prot_col,
            "n_fragments": nfrag_col,
        }, copy=False)
        del cid_arr, base_peptide_id, pf_col, chg_col, mz_col, rt_col, prot_col, nfrag_col

        # 1/K0 only from a library that has it: written as NaN, which arrow stores as null.
        if im_raw is not None:
            im = im_raw.where(np.isfinite(im_raw) & (im_raw > 0))
            n_im = int(im.notna().sum())
            if n_im:
                prec["predicted_im"] = im.astype(np.float64)
                print(f"ion mobility: {n_im} of {len(prec)} precursors carry a library 1/K0 (from "
                      f"{im_col}); {len(prec) - n_im} are null")
            else:
                print(f"ion mobility: no finite positive value in {im_col}; written without predicted_im")
            del im, im_raw
        else:
            print("ion mobility: no IM column in the library; written without predicted_im")

        cid_remap = None
        table = None
        if remap_fasta is not None:
            del annotations
            from remap_library import remap_precursors
            out, _, _ = remap_precursors(
                prec, remap_fasta, unmapped=remap_unmapped, rule=remap_rule
            )
            old_cid_kept = out["candidate_id"].to_numpy(dtype=np.int64)
            n_prec_out = len(out)
            cid_remap = np.full(
                n_prec, -1, dtype=np.int32 if n_prec_out <= 0x7FFF_FFFF else np.int64
            )
            cid_remap[old_cid_kept] = np.arange(n_prec_out, dtype=cid_remap.dtype)
            out["candidate_id"] = np.arange(n_prec_out, dtype=np.uint32)
            out = out.reset_index(drop=True)
            del prec, old_cid_kept
            prec = out
            del out
            n_frag_expected = int(prec["n_fragments"].sum())
            if not no_annotations and out_annotations is not None:
                table = annotation_table_from_precursors(prec)
        else:
            n_prec_out = n_prec
            n_frag_expected = n_frag_total
            # Protein annotations, in the precursor table's own columns (#299): one table per distinct
            # protein string, from the library's protein cells, completed from the FASTA when one is
            # given, then looked up for every precursor.
            if annotate:
                table = annotations.table()
                del annotations
                if fasta is not None:
                    fasta_rows = fasta_annotations(fasta)
                    proteins = sorted(set(prec["protein"]) - {"UNASSIGNED"})
                    n_fill = complete_from_fasta(table, proteins, fasta_rows, fasta_index(fasta_rows))
                    print(f"protein annotations: {n_fill} protein entr(ies) completed from {fasta} "
                          f"({len(fasta_rows)} FASTA proteins)")
                annotate_precursors(prec, table)
                n_genes = sum(1 for r in table.values() if r.get("genes"))
                print(f"protein annotations: {len(table)} protein entr(ies) with accessions, entry names "
                      f"and genes ({n_genes} with a gene), in the protein_ids, protein_names and genes "
                      f"columns of {outp}")
            else:
                del annotations
                if not no_annotations:
                    print("protein annotations: none (the library has neither Protein.Ids nor Protein.Names"
                          + ("; --fasta cannot name proteins the library does not map" if fasta else "")
                          + "); a search on this library warns and leaves the TSVs' protein_ids, "
                          "protein_names and genes empty")

        prot_out_s = prec["protein"].astype(str) if isinstance(prec["protein"].dtype, pd.CategoricalDtype) else prec["protein"]
        n_hum = int(prot_out_s.str.contains("_HUMAN").sum())
        n_yea = int(prot_out_s.str.contains("_YEAS").sum())
        n_eco = int(prot_out_s.str.contains("_ECOLI").sum())
        del prot_out_s
        write_engine_parquet(prec, outp)
        if not no_annotations:
            beside = annotations_path(outp)
            if out_annotations is not None:
                n_ann = write_protein_annotations(table or {}, out_annotations)
                if remap_fasta is not None:
                    print(f"protein annotations: the side table at {out_annotations} written for the "
                          f"remapped proteins ({n_ann} entr(ies))")
                else:
                    print(f"protein annotations: {n_ann} protein entr(ies) also written as a side table "
                          f"-> {out_annotations}")
            if (os.path.isfile(beside) and (out_annotations is None or os.path.normcase(
                    os.path.abspath(out_annotations)) != os.path.normcase(beside))):
                # Written by an earlier import for another library; the engine reads it beside a
                # library without the columns, so it would annotate a later library wrongly.
                os.remove(beside)
                print(f"protein annotations: removed {beside}, left by an earlier import")
        del prec, table

        raw_seq_index = sorted_pair_keys = sorted_old_cids = key_index = None
        if pf_injective and can_pack_all:
            lookup_mode = "packed"
            raw_seq_index = pd.Index(uniq_raw_all)
            pair_keys = (raw_codes_all.astype(np.int64) << 8) | chg_for_lookup
            order = np.argsort(pair_keys, kind="mergesort")
            sorted_pair_keys = pair_keys[order]
            sorted_old_cids = order.astype(np.int32 if n_prec <= 0x7FFF_FFFF else np.int64)
            del pair_keys, order
        elif pf_injective:
            lookup_mode = "multi"
            key_index = pd.MultiIndex.from_arrays(
                [pd.Index(uniq_raw_all).take(raw_codes_all), chg_for_lookup]
            )
        else:
            lookup_mode = "pf_str"
            key_index = pd.Index(pf_fallback_key)
        del uniq_raw_all, raw_codes_all, chg_for_lookup, pf_fallback_key
        gc.collect()
        pa.default_memory_pool().release_unused()

        def _build_pass2_batch(rg_idx):
            tbl = pf.read_row_group(rg_idx, columns=read_cols_2, use_threads=False)
            tbl, seq_codes, uniq_seqs, charge_arr, _ = _filter_arrow_batch(tbl, charge_by_basic)
            if tbl.num_rows == 0:
                return None, None
            if lookup_mode == "packed":
                u_gsid = raw_seq_index.get_indexer(uniq_seqs)
                used_sc = np.unique(seq_codes)
                if (u_gsid[used_sc] < 0).any():
                    raise RuntimeError("pass 2 met a precursor key that pass 1 did not record")
                if int(charge_arr.min()) < 0 or int(charge_arr.max()) >= 256:
                    raise RuntimeError("pass 2 met a precursor key that pass 1 did not record")
                q_keys = (u_gsid[seq_codes].astype(np.int64) << 8) | charge_arr.astype(np.int64)
                pos = np.searchsorted(sorted_pair_keys, q_keys, side="left")
                valid = pos < sorted_pair_keys.size
                if valid.any():
                    valid[valid] = sorted_pair_keys[pos[valid]] == q_keys[valid]
                if not valid.all():
                    raise RuntimeError("pass 2 met a precursor key that pass 1 did not record")
                old_cand = sorted_old_cids[pos]
            elif lookup_mode == "multi":
                q_key = pd.MultiIndex.from_arrays(
                    [pd.Index(uniq_seqs).take(seq_codes), charge_arr.astype(np.int64)]
                )
                old_cand = key_index.get_indexer(q_key)
                if (old_cand < 0).any():
                    raise RuntimeError("pass 2 met a precursor key that pass 1 did not record")
            else:
                uniq_pf_rg = [to_proforma(u) for u in uniq_seqs]
                q_key = (
                    pd.Series(pd.Index(uniq_pf_rg).take(seq_codes))
                    + "/"
                    + pd.Series(charge_arr).astype(str)
                )
                old_cand = key_index.get_indexer(q_key)
                if (old_cand < 0).any():
                    raise RuntimeError("pass 2 met a precursor key that pass 1 did not record")

            if cid_remap is not None:
                cand = cid_remap[old_cand]
                keep_f = cand >= 0
                if not keep_f.any():
                    return None, None
                if not keep_f.all():
                    tbl = tbl.filter(pa.array(keep_f))
                    cand = cand[keep_f]
            else:
                cand = old_cand

            ft_col = tbl.column("Fragment.Type").combine_chunks()
            if pa.types.is_string(ft_col.type) or pa.types.is_large_string(ft_col.type):
                t_dict = pc.dictionary_encode(ft_col)
                t_codes = t_dict.indices.to_numpy(zero_copy_only=False)
                t_vals = t_dict.dictionary.to_pylist()
            else:
                t_codes, t_vals_idx = pd.factorize(ft_col.to_pandas(use_threads=False).astype(str), sort=False)
                t_vals = t_vals_idx.tolist()
            ordinal_arr = (
                tbl.column("Fragment.Series.Number")
                .combine_chunks()
                .to_numpy(zero_copy_only=False)
                .astype(np.int32, copy=False)
            )
            fc_arr = (
                tbl.column("Fragment.Charge")
                .combine_chunks()
                .to_numpy(zero_copy_only=False)
                .astype(np.int32, copy=False)
            )
            if (
                ordinal_arr.size > 0
                and int(ordinal_arr.min()) >= 0
                and int(ordinal_arr.max()) < (1 << 20)
                and int(fc_arr.min()) >= 0
                and int(fc_arr.max()) < (1 << 20)
                and len(t_vals) < (1 << 22)
            ):
                tri = (
                    (t_codes.astype(np.int64) << 40)
                    | (ordinal_arr.astype(np.int64) << 20)
                    | fc_arr.astype(np.int64)
                )
                tri_codes, tri_uniq = pd.factorize(tri, sort=False)
                u_name = []
                u_ion = []
                for v in tri_uniq.tolist():
                    tc = v >> 40
                    o = (v >> 20) & 0xFFFFF
                    z = v & 0xFFFFF
                    tv = t_vals[tc]
                    u_name.append(f"{tv}{o}^{z}" if z > 1 else f"{tv}{o}")
                    u_ion.append(tv.lower())
            else:
                pairs_tri = [
                    (t_vals[int(tc)], int(o), int(z))
                    for tc, o, z in zip(t_codes, ordinal_arr, fc_arr)
                ]
                tri_codes, tri_uniq = pd.factorize(pd.Series(pairs_tri, dtype=object), sort=False)
                u_name = [f"{tv}{o}^{z}" if z > 1 else f"{tv}{o}" for tv, o, z in tri_uniq]
                u_ion = [tv.lower() for tv, _, _ in tri_uniq]
            idx_arr = pa.array(tri_codes.astype(np.int32, copy=False))
            name_col = pc.take(pa.array(u_name, pa.string()), idx_arr)
            ion_col = pc.take(pa.array(u_ion, pa.string()), idx_arr)

            prod_mz = tbl.column("Product.Mz").combine_chunks()
            bins = mz_bins(prod_mz.to_numpy(zero_copy_only=False))
            mz_col = prod_mz if prod_mz.type == pa.float64() else prod_mz.cast(pa.float64())
            int_raw = tbl.column("Relative.Intensity").combine_chunks()
            int_col = int_raw if int_raw.type == pa.float32() else int_raw.cast(pa.float32())
            out_tbl = pa.table({
                "candidate_id": pa.array(cand.astype(np.uint32, copy=False), pa.uint32()),
                "mz": mz_col,
                "predicted_intensity": int_col,
                "name": name_col,
                "ion_type": ion_col,
                "ordinal": pa.array(ordinal_arr, pa.int32()),
                "frag_charge": pa.array(fc_arr, pa.int32()),
                "cardinality": pa.array(card[bins].astype(np.int32, copy=False), pa.int32()),
            }, schema=FRAGMENT_SCHEMA)
            return out_tbl, cand

        # ---- pass 2: the fragment table (direct bucket partition when large) ----
        n_written = 0
        lo, hi = 0, max(0, n_prec_out - 1)
        span = hi - lo + 1
        desired_buckets = max(
            64,
            (n_frag_expected + SORT_TARGET_BUCKET_ROWS - 1) // SORT_TARGET_BUCKET_ROWS,
        )
        fanout = max(1, min(desired_buckets, SORT_MAX_OPEN_WRITERS, span))
        use_direct_buckets = (n_frag_expected > SORT_TARGET_BUCKET_ROWS) and (fanout > 1)
        if not use_direct_buckets:
            is_mono = True
            prev_max_cid = None
            with atomic_output(outf) as tmp_outf:
                with pq.ParquetWriter(tmp_outf, FRAGMENT_SCHEMA, compression="snappy") as writer:
                    for rg in range(pf.num_row_groups):
                        out_tbl, cand = _build_pass2_batch(rg)
                        if out_tbl is None:
                            pa.default_memory_pool().release_unused()
                            continue
                        if is_mono:
                            if (
                                (cand.size > 1 and np.any(cand[1:] < cand[:-1]))
                                or (prev_max_cid is not None and int(cand[0]) < prev_max_cid)
                            ):
                                is_mono = False
                            else:
                                prev_max_cid = int(cand[-1])
                        writer.write_table(out_tbl)
                        n_written += out_tbl.num_rows
                        del out_tbl, cand
                        pa.default_memory_pool().release_unused()
            del raw_seq_index, sorted_pair_keys, sorted_old_cids, key_index, cid_remap, card
            gc.collect()
            pa.default_memory_pool().release_unused()
            if not is_mono:
                sort_fragments_by_candidate(outf)
        else:
            work = tempfile.mkdtemp(
                prefix="sort_fragments_",
                dir=os.path.dirname(os.path.abspath(str(outf))) or None,
            )
            try:
                with contextlib.ExitStack() as stack:
                    partitioner = BucketPartitioner(work, fanout, lo, hi, FRAGMENT_SCHEMA, stack)
                    for rg in range(pf.num_row_groups):
                        out_tbl, cand = _build_pass2_batch(rg)
                        if out_tbl is None:
                            pa.default_memory_pool().release_unused()
                            continue
                        n_written += out_tbl.num_rows
                        partitioner.add_table(out_tbl)
                        del out_tbl, cand
                        pa.default_memory_pool().release_unused()
                    bucket_paths = partitioner.finish()
                del raw_seq_index, sorted_pair_keys, sorted_old_cids, key_index, cid_remap, card
                gc.collect()
                pa.default_memory_pool().release_unused()
                written_sorted = 0
                with atomic_output(outf) as tmp_outf:
                    with pq.ParquetWriter(tmp_outf, FRAGMENT_SCHEMA, compression="snappy") as out_writer:
                        for bp in bucket_paths:
                            written_sorted += _sort_and_stream_bucket(
                                bp, out_writer, FRAGMENT_SCHEMA, SORT_TARGET_BUCKET_ROWS, work, depth=0
                            )
                    if written_sorted != n_written:
                        raise RuntimeError(
                            f"sort_fragments_by_candidate: wrote {written_sorted} of {n_written} rows"
                        )
            finally:
                shutil.rmtree(work, ignore_errors=True)

    if n_written != n_frag_expected:
        raise RuntimeError(f"fragment rows: pass 1 counted {n_frag_expected}, pass 2 wrote {n_written}")

    print(f"target precursors {n_prec_out} (human {n_hum}, yeast {n_yea}, ecoli {n_eco}), "
          f"fragments {n_written} -> {outp}, {outf}")


if __name__ == "__main__":
    main()
