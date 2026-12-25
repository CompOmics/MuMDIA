"""Build reverse-sequence decoys from the target half of a library, with a
guaranteed no-overlap-with-targets invariant (clean-room; docs/13_sidecars.md).

Each target is reversed keeping the C-terminal residue fixed. Reversal preserves
residue composition, so the decoy keeps the target's precursor m/z + iRT
(co-isolates/co-elutes), while fragment m/z are the REAL b/y of the reversed
sequence (recomputed from residue masses) and intensities are copied ion-for-ion.
The output is therefore not a library to search: copied decoy intensities make the reported
FDR optimistic, so run `predict_decoys.py build` on it first, which replaces them with
predicted spectra for the decoy sequences.

No-overlap invariant: a reversed sequence whose stripped form collides with ANY
real target stripped sequence (palindrome, or reverse == another target) is
re-scrambled with a stable per-peptide-seeded Fisher-Yates on the interior; if
still colliding after MAX_TRIES, its target/decoy precursor pair is dropped
together. A final assertion enforces
decoy_stripped ∩ target_stripped == {}. Sequences are compared with I and L
treated as one residue (`il_key`): they are isobaric and give the same fragments, so
the reversal of IEVNVELR, LEVNVEIR, IS that target to the instrument, and a decoy
that equals any target up to I/L collects the target's real signal. The decoy peptidoform is the reversed
sequence itself (label matches its fragments), not DECOY_<target>.

The m/z calculator is validated against the library's own target fragment m/z
before writing (aborts if the residue-mass model is inconsistent).

Usage: python make_reverse_decoys.py <in_prec> <in_frag> <out_prec> <out_frag>

The precursor table is held in memory (one row per target); the fragment table is
streamed one parquet row group at a time and the decoy fragment m/z are computed
from per-decoy cumulative residue masses with array lookups, so a library of
hundreds of millions of fragment rows is a matter of minutes and a few GB rather
than a per-fragment Python loop over a table that must fit in RAM.
"""
import array, gc, sys, re
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
# The engine rejects `large_string` parquet columns ("column 'peptidoform' is not
# utf8"), and `to_parquet` picks the width itself: pandas 3.x chooses the large
# variant, so this helper silently emitted libraries the engine would not load.
from _lib_io import (FRAGMENT_SCHEMA, NTERM, WRITE_ROW_GROUP, atomic_output,
                    embed_annotations, il_key, narrow_table, narrow_type,
                    retire_side_table, sort_fragments_by_candidate, strip_decoy,
                    write_engine_parquet)
from _unimod import MASS_BY_NAME

RES = {
    'G':57.021463735,'A':71.037113805,'S':87.032028435,'P':97.052763875,'V':99.068413945,
    'T':101.047678505,'C':103.009184505,'L':113.084064015,'I':113.084064015,'N':114.042927470,
    'D':115.026943065,'Q':128.058577540,'K':128.094963050,'E':129.042593135,'M':131.040484645,
    'H':137.058911875,'F':147.068413945,'R':156.101111050,'Y':163.063328575,'W':186.079312980,
}
# Every modification in the catalogue (`_unimod.py`, the engine's `modifications.json`),
# so a name the engine accepts always has a mass here.
UNIMOD = dict(MASS_BY_NAME)
WATER=18.010564684; PROTON=1.007276466812
TOK=re.compile(r'([A-Z])(\[[^\]]*\])?')
# A whole residue string: residues, each optionally followed by one bracketed modification.
RESIDUES=re.compile(r'(?:[A-Z](?:\[[^\]]*\])?)*')
# Fast-path matcher for unmodified peptides made strictly of the 20 standard residues.
_SIMPLE_AA = re.compile(r'^[ACDEFGHIKLMNPQRSTVWY]+$')
_RES_MASS_LUT = np.zeros(128, dtype=np.float64)
for _aa, _m in RES.items():
    _RES_MASS_LUT[ord(_aa)] = _m
MAX_TRIES=30

def split_nterm(pform):
    """peptidoform -> (N-terminal group name or '', the residue string after it).

    The group belongs to the N-terminus, not to a residue, so a reversed or scrambled
    decoy keeps it at its own N-terminus. Read as residues, the 'A' of `[Acetyl]-` was
    parsed as an alanine: the decoy gained a residue and lost the acetyl, and its
    precursor no longer matched its target's.
    """
    pform = strip_decoy(pform)
    m = NTERM.match(pform)
    if m:
        return m.group(1), pform[m.end():]
    return '', pform

def nterm(pform):
    """The N-terminal group name of a peptidoform, or ''."""
    return split_nterm(pform)[0]

def parse(pform):
    """peptidoform (DECOY_ stripped) -> list of (residue, modname|'') tokens.

    Residues only: the N-terminal group is `nterm(pform)`. Anything else that is not a
    residue string (a C-terminal group, a stray bracket) yields an unknown residue '?', so
    `valid` refuses the precursor and it is reported rather than misread.
    """
    _, rest = split_nterm(pform)
    toks = [(res, mod[1:-1] if mod else '') for res,mod in TOK.findall(rest)]
    if not RESIDUES.fullmatch(rest):
        toks.append(('?', ''))
    return toks

class UnknownMod(Exception):
    """A modification this script cannot assign a mass to."""


def mod_mass(name):
    """Monoisotopic delta for a modification token, or raise.

    Raising rather than returning 0.0 is the whole point. The previous behaviour was
    `except: d = 0.0`, so any modification outside the names in UNIMOD, and any
    bracket content that is not a bare number, silently became a MASSLESS modification.
    The decoy's fragment m/z were then computed for the wrong molecule, so those decoys
    could not match anything, and a decoy that cannot match does not compete: the
    target-decoy null loses exactly the peptides carrying that modification and the
    reported q-values are optimistic for them. Nothing in the output distinguishes such
    a decoy from a good one.

    The sampled calculator check in `main` does not cover this. It compares 500
    precursors at the 99th percentile, so a modification on a small fraction of the
    library keeps p99 under the 5 ppm abort threshold and passes.

    The engine's own parser already treats this as an error
    (`MassError::UnknownModification`, `mumdia-core/src/mass.rs`), and
    `import_diann_lib.py` drops precursors carrying modifications it does not map. This
    is the third implementation of the same decision and was the only one that guessed.
    """
    if not name:
        return 0.0
    d = UNIMOD.get(name)
    if d is not None:
        return d
    try:
        # A numeric delta, as ProForma writes it: `[+79.966331]`, `[-17.026549]`.
        return float(name.lstrip('+'))
    except ValueError:
        raise UnknownMod(name) from None

def tmass(tok): return RES[tok[0]] + mod_mass(tok[1])
def valid(toks, nt=''):
    """Every residue has a mass AND every modification has a mass, the N-terminal group
    `nt` included.

    The modification half was missing, so a peptidoform with an unmodellable mod was
    called valid and went on to be reversed with that mod silently weighing nothing.
    """
    if len(toks) == 0 or not all(r in RES for r, _ in toks):
        return False
    for m in [nt] + [m for _, m in toks]:
        try:
            mod_mass(m)
        except UnknownMod:
            return False
    return True


def unknown_mods(toks, nt=''):
    """The modification names in `toks` and the N-terminal group `nt` that have no mass,
    for reporting."""
    out = []
    for m in [nt] + [m for _, m in toks]:
        try:
            mod_mass(m)
        except UnknownMod:
            out.append(m)
    return out
def stripped(toks): return ''.join(r for r,_ in toks)


def to_pform(toks, nt=''):
    return (f'[{nt}]-' if nt else '') + ''.join(r + (f'[{m}]' if m else '') for r,m in toks)
def reverse_keep_cterm(t): return t[:-1][::-1] + t[-1:] if len(t) >= 2 else t[:]

def frag_mz(toks, ion, ordinal, z, nt=''):
    if ion == 'b':
        # A b ion carries the N-terminus and therefore its group.
        s = mod_mass(nt) + sum(tmass(t) for t in toks[:ordinal])
    else:
        s = sum(tmass(t) for t in toks[len(toks)-ordinal:]) + WATER
    return (s + z*PROTON)/z

def splitmix(seed):
    x = seed & 0xFFFFFFFFFFFFFFFF
    while True:
        x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = x
        z = ((z ^ (z>>30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z>>27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        yield (z ^ (z>>31)) & 0xFFFFFFFFFFFFFFFF

def stable_seed(s):
    """Process-independent FNV-1a seed (unlike Python's randomized hash())."""
    h = 0xCBF29CE484222325
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h

def scramble(toks, gen):
    inter = toks[:-1][:]
    for i in range(len(inter)-1, 0, -1):
        j = next(gen) % (i+1)
        inter[i], inter[j] = inter[j], inter[i]
    return inter + toks[-1:]

def _cumulative_masses(toks_list, width, nterms=None):
    """Per peptide, the cumulative residue+modification mass after k residues, k = 0..L,
    zero-padded to `width` + 1 columns, plus each peptide's length. Feeds the
    vectorised b/y calculator: a b_k ion sums the first k residues, a y_k ion the last k.

    `nterms` (one group name per peptide, '' for none) starts each row at the N-terminal
    group's mass, so every b ion carries it and every y ion (a difference of two
    cumulative sums) does not."""
    n = len(toks_list)
    cum = np.zeros((n, width + 1), dtype=np.float64)
    length = np.zeros(n, dtype=np.int64)
    for i, toks in enumerate(toks_list):
        L = len(toks)
        length[i] = L
        acc = mod_mass(nterms[i]) if nterms else 0.0
        cum[i, 0] = acc
        for k, tok in enumerate(toks):
            acc += tmass(tok)
            cum[i, k + 1] = acc
    return cum, length


def _fragment_mz(cum, length, rows, ion_is_b, ordinal, z):
    """Vectorised `frag_mz`: `rows` indexes peptides in `cum`, the rest are per-fragment
    arrays. Same arithmetic as the scalar version, including the ordinal clamp."""
    k = np.minimum(ordinal, length[rows])
    total = cum[rows, length[rows]]
    b = cum[rows, k]
    y = total - cum[rows, length[rows] - k] + WATER
    s = np.where(ion_is_b, b, y)
    return (s + z * PROTON) / z


def _fragment_mz_csr(cum_flat, cum_off, cum_len, u_idx, ion_is_b, ordinal, z):
    """Vectorised `frag_mz` over flat 1D CSR cumulative masses indexed by unique peptidoform `u_idx`."""
    lengths = cum_len[u_idx].astype(np.int64)
    base = cum_off[u_idx]
    k = np.minimum(ordinal, lengths)
    total = cum_flat[base + lengths]
    b = cum_flat[base + k]
    y = total - cum_flat[base + lengths - k] + WATER
    s = np.where(ion_is_b, b, y)
    return (s + z * PROTON) / z


_CAST_COL_TYPES = {
    "candidate_id": pa.uint32(),
    "peptidoform_id": pa.uint32(),
    "base_peptide_id": pa.uint32(),
    "charge": pa.int32(),
    "predicted_irt": pa.float32(),
    "n_fragments": pa.int32(),
    "label": pa.string(),
    "protein": pa.string(),
    "peptidoform": pa.string(),
}


_BASE_FRAG_SCHEMA = pa.schema(list(FRAGMENT_SCHEMA)[1:])


def _build_pair_tables(tbl, tgt_new, dec_new, dmz):
    base_cols = {
        "predicted_intensity": tbl.column("predicted_intensity"),
        "name": tbl.column("name"),
        "ion_type": tbl.column("ion_type"),
        "ordinal": tbl.column("ordinal"),
        "frag_charge": tbl.column("frag_charge"),
        "cardinality": tbl.column("cardinality"),
    }
    tgt_tbl = pa.table({
        "candidate_id": pa.array(tgt_new.astype(np.uint32, copy=False), pa.uint32()),
        "mz": tbl.column("mz"),
        **base_cols,
    }, schema=FRAGMENT_SCHEMA)
    dec_tbl = pa.table({
        "candidate_id": pa.array(dec_new.astype(np.uint32, copy=False), pa.uint32()),
        "mz": pa.array(dmz, pa.float64()),
        **base_cols,
    }, schema=FRAGMENT_SCHEMA)
    return tgt_tbl, dec_tbl


def _emit_merged_sorted(tbl, tgt_new, dec_new, dmz, writer):
    tgt_tbl, dec_tbl = _build_pair_tables(tbl, tgt_new, dec_new, dmz)
    combined = pa.concat_tables([tgt_tbl, dec_tbl])
    del tgt_tbl, dec_tbl
    comb_cid = np.concatenate([tgt_new, dec_new])
    idx_dtype = np.int32 if comb_cid.size <= 0x7FFF_FFFF else np.int64
    order = np.argsort(comb_cid, kind="stable").astype(idx_dtype, copy=False)
    n_comb = comb_cid.size
    del comb_cid
    for s0 in range(0, n_comb, WRITE_ROW_GROUP):
        s1 = min(s0 + WRITE_ROW_GROUP, n_comb)
        chunk = combined.take(pa.array(order[s0:s1]))
        writer.write_table(chunk, row_group_size=WRITE_ROW_GROUP)
        del chunk
    del combined, order
    return n_comb


def main():
    inp, inf, outp, outf = sys.argv[1:5]
    prec = pd.read_parquet(inp)
    # The protein annotations travel in the precursor table's columns, and each decoy below is
    # a copy of its target's row, so it carries its target's values; a library from before
    # the columns existed gets them from the side table beside it.
    prec, _ = embed_annotations(prec, inp)
    is_tgt = (prec["label"] == "target").to_numpy()
    if is_tgt.all():
        tprec = prec.reset_index(drop=True)
    else:
        tprec = prec.loc[is_tgt].copy().reset_index(drop=True)
    del prec, is_tgt
    gc.collect()
    pa.default_memory_pool().release_unused()
    if len(tprec) == 0:
        sys.exit("ABORT: no target precursors found in input library")
    tids = tprec["candidate_id"].to_numpy(dtype=np.int64)
    off = int(tids.max()) + 1

    # --- validate m/z calculator against library target fragments ---
    # Up to 500 target precursors from the first row group of the fragment table,
    # before reversal and before creating any output file.
    with pq.ParquetFile(inf) as pf:
        if pf.num_row_groups == 0:
            sys.exit("ABORT: no target fragments found to validate the m/z calculator against")
        rg0 = pf.read_row_group(0, columns=["candidate_id", "ion_type", "ordinal", "frag_charge", "mz"])
        cid_to_trow = np.full(off, -1, dtype=np.int32 if len(tprec) < (1 << 31) else np.int64)
        cid_to_trow[tids] = np.arange(len(tprec), dtype=cid_to_trow.dtype)
        rg_cid = rg0.column("candidate_id").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64)
        sel_t = (rg_cid >= 0) & (rg_cid < off)
        if sel_t.any():
            sel_t[sel_t] = cid_to_trow[rg_cid[sel_t]] >= 0
        tgt_rg_cids = rg_cid[sel_t]
        first500_arr = pd.unique(tgt_rg_cids)[:500]
        if len(first500_arr) == 0:
            sys.exit("ABORT: no target fragments found to validate the m/z calculator against")
        sel_500 = np.isin(rg_cid, first500_arr)
        sample = rg0.filter(pa.array(sel_500)).to_pandas()
        del rg0, rg_cid, sel_t, tgt_rg_cids, first500_arr, sel_500
        err = []
        pform_col = tprec["peptidoform"]
        for cid, g in sample.groupby("candidate_id", sort=True):
            trow = int(cid_to_trow[int(cid)])
            if trow < 0:
                continue
            pf_str = str(pform_col.iat[trow])
            t = parse(pf_str)
            nt = nterm(pf_str)
            if not valid(t, nt):
                continue
            for x in g.itertuples():
                err.append(1e6 * abs(frag_mz(t, x.ion_type, int(x.ordinal), int(x.frag_charge), nt) - x.mz) / x.mz)
        del sample, cid_to_trow, pform_col
        err = np.array(err)
        if len(err) == 0:
            sys.exit("ABORT: no target fragments found to validate the m/z calculator against")
        p99 = np.percentile(err, 99)
        print(f"calculator vs library: median {np.median(err):.2f} ppm, 99th {p99:.2f} ppm, max {err.max():.2f} ppm", flush=True)
        if p99 > 5.0:
            sys.exit(f"ABORT: m/z calculator inconsistent (99th {p99:.1f} ppm > 5)")
        del err

        # --- deduplicate by unique peptidoform in ascending first-cid order ---
        pf_codes, uniq_pfs_idx = pd.factorize(tprec["peptidoform"].astype(str), sort=False)
        uniq_pfs = uniq_pfs_idx.tolist()
        n_uniq = len(uniq_pfs)
        pf_counts = np.bincount(pf_codes, minlength=n_uniq)
        if len(tids) <= 1 or bool(np.all(tids[1:] >= tids[:-1])):
            u_order = range(n_uniq)
        else:
            first_cid = np.full(n_uniq, np.iinfo(np.int64).max, dtype=np.int64)
            np.minimum.at(first_cid, pf_codes, tids)
            u_order = np.argsort(first_cid, kind="mergesort")
            del first_cid
        del uniq_pfs_idx

        # Pass A: target stripped I/L key set over unique peptidoforms.
        target_stripped = set()
        simple_match = _SIMPLE_AA.match
        for pf_s in uniq_pfs:
            if simple_match(pf_s):
                target_stripped.add(il_key(pf_s))
            else:
                target_stripped.add(il_key(stripped(parse(pf_s))))

        # Pass B: validate, warn unmapped mods (weighted by charge/row count), reverse/scramble
        # in ascending first-cid order, and populate CSR cumulative residue+mod masses.
        unmapped = {}
        decoy_owner = {}
        uniq_decoy_pf = np.empty(n_uniq, dtype=object)
        uniq_kept = np.zeros(n_uniq, dtype=bool)
        cum_off = np.full(n_uniq, -1, dtype=np.int64)
        cum_len = np.zeros(n_uniq, dtype=np.int32)
        cum_buf = array.array("d")
        palin = scr = drop = invalid = 0
        res_lut = _RES_MASS_LUT

        def conflicts(sequence, source):
            key = il_key(sequence)
            owner = decoy_owner.get(key)
            return key in target_stripped or (owner is not None and owner != source)

        for u in u_order:
            u_i = int(u)
            pf_s = uniq_pfs[u_i]
            cnt = int(pf_counts[u_i])
            if simple_match(pf_s):
                source = pf_s
                cand_s = pf_s[:-1][::-1] + pf_s[-1:] if len(pf_s) >= 2 else pf_s
                tries = 0
                if conflicts(cand_s, source):
                    palin += cnt
                    gen = splitmix(stable_seed(source) ^ 0xD1CE)
                    chars = list(pf_s)
                    cand_chars = scramble(chars, gen)
                    cand_s = "".join(cand_chars)
                    tries = 1
                    while conflicts(cand_s, source) and tries < MAX_TRIES:
                        cand_chars = scramble(chars, gen)
                        cand_s = "".join(cand_chars)
                        tries += 1
                if conflicts(cand_s, source):
                    drop += cnt
                    continue
                if tries > 0:
                    scr += cnt
                decoy_owner.setdefault(il_key(cand_s), source)
                uniq_decoy_pf[u_i] = "DECOY_" + cand_s
                uniq_kept[u_i] = True
                cum_off[u_i] = len(cum_buf)
                cum_len[u_i] = len(cand_s)
                acc = 0.0
                cum_buf.append(acc)
                for ch in cand_s:
                    acc += float(res_lut[ord(ch)])
                    cum_buf.append(acc)
            else:
                nt, _ = split_nterm(pf_s)
                t = parse(pf_s)
                um = unknown_mods(t, nt)
                if um:
                    for m in um:
                        unmapped[m] = unmapped.get(m, 0) + cnt
                if not valid(t, nt):
                    invalid += cnt
                    continue
                source = stripped(t)
                cand = reverse_keep_cterm(t)
                cand_seq = stripped(cand)
                tries = 0
                if conflicts(cand_seq, source):
                    palin += cnt
                    gen = splitmix(stable_seed(source) ^ 0xD1CE)
                    cand = scramble(t, gen)
                    cand_seq = stripped(cand)
                    tries = 1
                    while conflicts(cand_seq, source) and tries < MAX_TRIES:
                        cand = scramble(t, gen)
                        cand_seq = stripped(cand)
                        tries += 1
                if conflicts(cand_seq, source):
                    drop += cnt
                    continue
                if tries > 0:
                    scr += cnt
                decoy_owner.setdefault(il_key(cand_seq), source)
                uniq_decoy_pf[u_i] = "DECOY_" + to_pform(cand, nt)
                uniq_kept[u_i] = True
                cum_off[u_i] = len(cum_buf)
                cum_len[u_i] = len(cand)
                acc = mod_mass(nt)
                cum_buf.append(acc)
                for tok in cand:
                    acc += tmass(tok)
                    cum_buf.append(acc)

        if unmapped:
            listed = ", ".join(f"{k!r} x{v}" for k, v in sorted(unmapped.items()))
            print(f"WARNING: {sum(unmapped.values())} precursors carry a modification with no "
                  f"mass in this script's table and will get NO decoy: {listed}", flush=True)
            print("         Add the modification to mumdia-core/src/modifications.json and "
                  "regenerate scripts/_unimod.py, or use a library whose modifications are "
                  "written as numeric deltas.", flush=True)
        print(f"reverse: target-collisions={palin} resolved-by-scramble={scr} dropped={drop} skipped-nonstd={invalid}", flush=True)

        ov_cnt = sum(1 for k in decoy_owner if k in target_stripped)
        print(f"FINAL overlap decoy-vs-target stripped = {ov_cnt} (must be 0)", flush=True)
        assert ov_cnt == 0, f"overlap invariant violated: {ov_cnt}"
        assert len(decoy_owner) == len(set(decoy_owner.values())), "distinct targets share a decoy sequence"
        del target_stripped, decoy_owner, pf_counts
        cum_flat = np.frombuffer(cum_buf, dtype=np.float64)

        # --- keep target/decoy populations paired and stream outp in WRITE_ROW_GROUP chunks ---
        row_kept = uniq_kept[pf_codes]
        kept_row_idx = np.flatnonzero(row_kept)
        M = len(kept_row_idx)
        u_of_cid = np.full(off, -1, dtype=np.int32)
        u_of_cid[tids[kept_row_idx]] = pf_codes[kept_row_idx].astype(np.int32)

        raw_schema = pa.Schema.from_pandas(tprec, preserve_index=False)
        out_schema = pa.schema([
            pa.field(f.name, _CAST_COL_TYPES.get(f.name, narrow_type(f.type)), f.nullable)
            for f in raw_schema
        ])

        o2n = np.full(2 * off + 1, -1, dtype=np.int64)
        t_mz_mono = True
        t_cids_mono = True
        if M > 0:
            t_mz = tprec["precursor_mz"].to_numpy(dtype=np.float64)[kept_row_idx]
            kept_tids = tids[kept_row_idx]
            t_cids_mono = M <= 1 or bool(np.all(kept_tids[1:] >= kept_tids[:-1]))
            del kept_tids
            t_mz_mono = M <= 1 or bool(np.all(t_mz[1:] >= t_mz[:-1]))
            if t_mz_mono:
                t_order = np.arange(M, dtype=np.int64)
                s_mz = t_mz
            else:
                t_order = np.argsort(t_mz, kind="mergesort")
                s_mz = t_mz[t_order]
            del t_mz
            is_new = np.empty(M, dtype=bool)
            is_new[0] = True
            is_new[1:] = s_mz[1:] != s_mz[:-1]
            run_starts = np.flatnonzero(is_new)
            run_lens = np.diff(np.append(run_starts, M))
            run_id = np.cumsum(is_new) - 1
            idx_m = np.arange(M, dtype=np.int64)
            out_t_pos = run_starts[run_id] + idx_m
            out_d_pos = out_t_pos + run_lens[run_id]

            kept_sorted_rows = kept_row_idx[t_order]
            sorted_orig_cids = tids[kept_sorted_rows]
            o2n[sorted_orig_cids] = out_t_pos
            o2n[sorted_orig_cids + off] = out_d_pos

            src_row = np.empty(2 * M, dtype=np.int32 if len(tprec) < (1 << 31) else np.int64)
            is_dec = np.empty(2 * M, dtype=bool)
            src_row[out_t_pos] = kept_sorted_rows
            is_dec[out_t_pos] = False
            src_row[out_d_pos] = kept_sorted_rows
            is_dec[out_d_pos] = True
            del out_t_pos, out_d_pos, kept_sorted_rows, sorted_orig_cids
            del t_order, s_mz, is_new, run_starts, run_lens, run_id, idx_m

        uniq_pfs_arr = np.asarray(uniq_pfs, dtype=object)
        n_targets_in = len(tprec)
        with atomic_output(outp) as tmp_outp:
            if M == 0:
                empty_df = tprec.iloc[:0].copy()
                for c, dt in [("candidate_id", "uint32"), ("peptidoform_id", "uint32"),
                              ("base_peptide_id", "uint32"), ("charge", "int32"),
                              ("predicted_irt", "float32"), ("n_fragments", "int32")]:
                    if c in empty_df.columns:
                        empty_df[c] = empty_df[c].astype(dt)
                write_engine_parquet(empty_df, tmp_outp)
                del empty_df
            else:
                with pq.ParquetWriter(tmp_outp, out_schema, compression="snappy") as pwriter:
                    for start in range(0, 2 * M, WRITE_ROW_GROUP):
                        end = min(start + WRITE_ROW_GROUP, 2 * M)
                        rows_c = src_row[start:end]
                        dec_c = is_dec[start:end]
                        chunk = tprec.iloc[rows_c].copy()
                        chunk["candidate_id"] = np.arange(start, end, dtype=np.uint32)
                        chunk["label"] = np.where(dec_c, "decoy", "target")
                        prot_c = chunk["protein"].astype(str).to_numpy(dtype=object)
                        d_local = np.flatnonzero(dec_c)
                        if d_local.size:
                            prot_c = prot_c.copy()
                            prot_c[d_local] = ["DECOY_" + p for p in prot_c[d_local]]
                        chunk["protein"] = prot_c
                        u_c = pf_codes[rows_c]
                        chunk["peptidoform"] = np.where(dec_c, uniq_decoy_pf[u_c], uniq_pfs_arr[u_c])
                        for c, dt in [("peptidoform_id", "uint32"), ("base_peptide_id", "uint32"),
                                      ("charge", "int32"), ("predicted_irt", "float32"),
                                      ("n_fragments", "int32")]:
                            if c in chunk.columns:
                                chunk[c] = chunk[c].astype(dt)
                        part = narrow_table(pa.Table.from_pandas(chunk, preserve_index=False))
                        if part.schema != out_schema:
                            part = part.cast(out_schema)
                        pwriter.write_table(part, row_group_size=WRITE_ROW_GROUP)
                        del chunk, part, rows_c, dec_c, prot_c, d_local, u_c
                        pa.default_memory_pool().release_unused()

        # Release all precursor memory before streaming fragments.
        del tprec, tids, pf_codes, uniq_pfs, uniq_pfs_arr, uniq_decoy_pf, uniq_kept
        del row_kept, kept_row_idx
        if M > 0:
            del src_row, is_dec
        gc.collect()
        pa.default_memory_pool().release_unused()

        # --- fragments: zero-copy Arrow streaming with exact tie-group carry when monotonic ---
        n_out = 0
        stream_sorted = t_mz_mono and t_cids_mono
        carry = None
        prev_max_emitted_cid = None
        with atomic_output(outf) as tmp_outf:
            with pq.ParquetWriter(tmp_outf, FRAGMENT_SCHEMA, compression="snappy") as writer:
                for rg in range(pf.num_row_groups):
                    rg_tbl = pf.read_row_group(rg)
                    if rg_tbl.num_rows == 0:
                        del rg_tbl
                        continue
                    old = rg_tbl.column("candidate_id").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
                    in_range = (old >= 0) & (old < off)
                    u = np.full(old.size, -1, dtype=np.int32)
                    if in_range.any():
                        u[in_range] = u_of_cid[old[in_range]]
                    sel = u >= 0
                    if not sel.any():
                        del rg_tbl, old, in_range, u, sel
                        continue
                    if not sel.all():
                        rg_tbl = rg_tbl.filter(pa.array(sel))
                        old = old[sel]
                        u = u[sel]
                    mz_col = rg_tbl.column("mz")
                    if mz_col.type != pa.float64():
                        mz_col = mz_col.cast(pa.float64())
                    int_col = rg_tbl.column("predicted_intensity")
                    if int_col.type != pa.float32():
                        int_col = int_col.cast(pa.float32())
                    ion_col = rg_tbl.column("ion_type")
                    if ion_col.type != pa.string():
                        ion_col = ion_col.cast(pa.string())
                    name_col = rg_tbl.column("name")
                    if name_col.type != pa.string():
                        name_col = name_col.cast(pa.string())
                    ord_col = rg_tbl.column("ordinal")
                    if ord_col.type != pa.int32():
                        ord_col = ord_col.cast(pa.int32())
                    fc_col = rg_tbl.column("frag_charge")
                    if fc_col.type != pa.int32():
                        fc_col = fc_col.cast(pa.int32())
                    card_col = rg_tbl.column("cardinality")
                    if card_col.type != pa.int32():
                        card_col = card_col.cast(pa.int32())
                    ion_is_b = pc.fill_null(pc.equal(ion_col, "b"), False).combine_chunks().to_numpy(zero_copy_only=False)
                    ordinal = ord_col.combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
                    z = fc_col.combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
                    dmz = _fragment_mz_csr(cum_flat, cum_off, cum_len, u, ion_is_b, ordinal, z)
                    tgt_new = o2n[old]
                    dec_new = o2n[old + off]
                    assert (tgt_new >= 0).all() and (dec_new >= 0).all()

                    tbl = pa.table({
                        "mz": mz_col,
                        "predicted_intensity": int_col,
                        "name": name_col,
                        "ion_type": ion_col,
                        "ordinal": ord_col,
                        "frag_charge": fc_col,
                        "cardinality": card_col,
                    }, schema=_BASE_FRAG_SCHEMA)
                    del rg_tbl, old, in_range, u, sel, ion_is_b, ordinal, z
                    if carry is not None:
                        c_tbl, c_tgt, c_dec, c_dmz = carry
                        tbl = pa.concat_tables([c_tbl, tbl])
                        tgt_new = np.concatenate([c_tgt, tgt_new])
                        dec_new = np.concatenate([c_dec, dec_new])
                        dmz = np.concatenate([c_dmz, dmz])
                        carry = None
                        del c_tbl, c_tgt, c_dec, c_dmz
                    if stream_sorted:
                        is_mono = (
                            (tgt_new.size <= 1 or not np.any(tgt_new[1:] < tgt_new[:-1]))
                            and (prev_max_emitted_cid is None or int(tgt_new[0]) >= prev_max_emitted_cid)
                            and (tbl.num_rows <= 2 * WRITE_ROW_GROUP)
                        )
                        if not is_mono:
                            stream_sorted = False
                            tgt_tbl, dec_tbl = _build_pair_tables(tbl, tgt_new, dec_new, dmz)
                            writer.write_table(tgt_tbl)
                            writer.write_table(dec_tbl)
                            n_out += tgt_tbl.num_rows + dec_tbl.num_rows
                            del tgt_tbl, dec_tbl
                        else:
                            last_tgt = int(tgt_new[-1])
                            split = int(np.searchsorted(dec_new, last_tgt, side="right"))
                            if split > 0:
                                n_out += _emit_merged_sorted(
                                    tbl.slice(0, split),
                                    tgt_new[:split],
                                    dec_new[:split],
                                    dmz[:split],
                                    writer,
                                )
                                prev_max_emitted_cid = max(
                                    int(tgt_new[split - 1]), int(dec_new[split - 1])
                                )
                            if split < tgt_new.size:
                                carry = (
                                    tbl.slice(split),
                                    tgt_new[split:],
                                    dec_new[split:],
                                    dmz[split:],
                                )
                    else:
                        tgt_tbl, dec_tbl = _build_pair_tables(tbl, tgt_new, dec_new, dmz)
                        writer.write_table(tgt_tbl)
                        writer.write_table(dec_tbl)
                        n_out += tgt_tbl.num_rows + dec_tbl.num_rows
                        del tgt_tbl, dec_tbl
                    del tbl, dmz, tgt_new, dec_new
                    pa.default_memory_pool().release_unused()
                if carry is not None:
                    if stream_sorted:
                        n_out += _emit_merged_sorted(*carry, writer)
                    else:
                        tgt_tbl, dec_tbl = _build_pair_tables(*carry)
                        writer.write_table(tgt_tbl)
                        writer.write_table(dec_tbl)
                        n_out += tgt_tbl.num_rows + dec_tbl.num_rows
                        del tgt_tbl, dec_tbl
                    carry = None

    del o2n, u_of_cid, cum_flat, cum_buf, cum_off, cum_len
    gc.collect()
    pa.default_memory_pool().release_unused()
    # Fall back to external sort only when input order/tie-group cap prevented streaming merge.
    if not stream_sorted:
        sort_fragments_by_candidate(outf)

    # A side table beside the output belongs to another library: this one carries its own.
    retire_side_table(inp, outp)
    print(f"targets_in={n_targets_in} targets_out={M} decoys={M} total_prec={2 * M} total_frag={n_out}", flush=True)
    print("NOTE: decoy intensities are copied from the targets; run predict_decoys.py build "
          "on this output before a search", file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
