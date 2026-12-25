"""Re-map the peptides of a MuMDIA library to the proteins of another FASTA (#319).

A library names, for every precursor, the proteins its peptide was found in: the `protein`
column, `;`-separated for a shared peptide. That column is the grouping key of every later
table (protein groups, protein q-values, quantities), and it is fixed when the library is
built or imported. A library predicted from one FASTA can be searched against another
database, such as the same proteome with contaminants or entrapment proteins added, or a
newer UniProt release, only when its peptides are mapped to that database again. This
helper does that, on any MuMDIA library: an imported one, a FASTA-built one, with or
without its decoys.

Mapping. A target peptide maps to every protein of the FASTA that contains its stripped
sequence as a peptide the engine's digest (`stages/digest.rs`) can produce, with I and L read
as one residue (they are isobaric, so the peptide is the same evidence for either protein):

- the occurrence starts at a protein start or a cut of the cleavage rule, and ends at the
  protein end or a cut. The rule is a preset of `digest.enzyme` (`--enzyme`, default
  `trypsin_p`, the engine's default) or a residue-pair rule (`--cleavage-rule K*,R*,!*P`);
  missed cleavages are not limited, since the library's peptides already chose them.
  `--enzyme any` (or `non_specific`) counts every occurrence, for a non-specific library
  such as an immunopeptidome. A plain substring rule is not the default because short
  peptides then match proteins they are no digestion product of: on a 0.85M-precursor
  E. coli library mapped to a human, yeast and E. coli FASTA, substring matching touched
  28,950 proteins, Trypsin/P 16,854;
- a protein start is position 0, or position 1 of a protein that begins with `M`: the
  N-terminal methionine-excision form (`digest.n_term_met_excision`; `--no-met-excision`
  turns it off);
- a peptidoform with a protein N-terminal modification group (`[Acetyl]-PEPK`, the names
  in `--protein-n-term-mods`, default `Acetyl`) maps only to the proteins it starts
  (`starts_protein`).

The new `protein` string is the matched proteins' FASTA keys joined with `;` in FASTA
order, the key being the header's first word, which is what `mumdia digest` writes
(`--protein-key accession` or `entry_name` use that field of a `db|ACCESSION|ENTRY_NAME`
header instead; a header without the field keeps its first word). The protein groups the
engine forms at rescore time follow from that column, so nothing else has to be rebuilt.

Peptides that the FASTA does not contain: `--unmapped drop` (default) removes them, their
decoys with them, so the library holds the FASTA's search space only; `--unmapped keep`
keeps them under the protein `UNASSIGNED`, the group the engine and the importer give a
peptide without a protein. The counts are printed either way.

Decoys are not mapped: a decoy row takes `DECOY_` plus the new protein of its target, the
target being the row with the same `(peptidoform_id, charge)` (what `make_reverse_decoys.py`
and `predict_decoys.py` pair on) or, failing that, the targets of its `base_peptide_id`
(the engine's picked-competition pairing). A decoy whose target was dropped is dropped.

Protein annotations (`protein_ids`, `protein_names`, `genes`) are rewritten from the new
FASTA's headers (`_lib_io.fasta_annotations`), because the old ones describe the old
proteins. A `protein_annotations.parquet` beside the output that is not the input's own is
removed (`retire_side_table`).

The remaining columns are kept. Rows are only removed, never reordered, so precursors stay
in ascending `precursor_mz`; `candidate_id` is renumbered to the contiguous range the
engine requires, and the fragment table is streamed one row group at a time with its ids
renumbered alike. The fragment `cardinality` column (how many library precursors share
each fragment m/z bin) is left as computed for the input library.

Usage:
  python remap_library.py <in_precursors> <in_fragments> <out_precursors> <out_fragments>
      --fasta <proteins.fasta> [--enzyme trypsin_p|trypsin|lys_c|...|any | --cleavage-rule <rule>]
      [--unmapped drop|keep] [--protein-key header|accession|entry_name]
      [--protein-n-term-mods Acetyl,...] [--no-met-excision] [--summary <out.json>]

The output may be the input (written through a temporary file).

`import_diann_lib.py --remap-fasta <fasta>` runs the same mapping on the imported targets.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from _lib_io import (NTERM, annotate_precursors, fasta_annotations, has_annotation_columns,
                     il_key, narrow_table, read_parquet_df, retire_side_table, strip_decoy,
                     stripped,
                     uniprot_fields, write_engine_parquet)

UNASSIGNED = "UNASSIGNED"


def n_term_group(peptidoform: str) -> str:
    """The N-terminal modification group of a peptidoform (`Acetyl` of `[Acetyl]-PEPK`),
    or ''."""
    m = NTERM.match(strip_decoy(peptidoform))
    return m.group(1) if m else ""


def read_fasta(path):
    """(key, sequence) of every FASTA record, as the engine's `digest::read_fasta` reads
    them: the key is the header's first word, the sequence upper-cased with whitespace
    trimmed from each line."""
    out = []
    key, seq = None, []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if key:
                    out.append((key, "".join(seq)))
                words = line[1:].split()
                key, seq = (words[0] if words else ""), []
            else:
                seq.append(line.strip().upper())
    if key:
        out.append((key, "".join(seq)))
    return out


def protein_key(fasta_key: str, kind: str) -> str:
    """The protein name a FASTA record is written under: its header's first word
    (`header`, as `mumdia digest` writes it), or the accession / entry name field of a
    `db|ACCESSION|ENTRY_NAME` word, falling back to the first word when the field is
    absent."""
    if kind == "header":
        return fasta_key
    acc, name = uniprot_fields(fasta_key)
    value = acc if kind == "accession" else name
    return value or fasta_key


# The engine's cleavage presets (`mumdia-core/src/enzymes.json`), name -> rule. A copy,
# because the scripts are shipped without the engine's sources; `test_remap_library.py`
# checks it against the file. `any` is no rule: every occurrence counts.
ENZYME_RULES = {
    "trypsin_p": "K*,R*",
    "trypsin": "K*,R*,!*P",
    "lys_c": "K*",
    "lys_n": "*K",
    "arg_c": "R*,!*P",
    "asp_n": "*D",
    "glu_c": "E*",
    "chymotrypsin": "F*,Y*,W*,!*P",
    "non_specific": "**",
}


def _res_idx(ch: str) -> int:
    if len(ch) == 1:
        o = ord(ch)
        if 65 <= o <= 90:
            return o - 65
    return 26


def _char_class_from_mask(mask: int) -> str:
    all_mask = (1 << 27) - 1
    if mask == all_mask:
        return "."
    if mask & (1 << 26):
        excluded = "".join(chr(65 + i) for i in range(26) if not (mask & (1 << i)))
        return f"[^{excluded}]" if excluded else "."
    included = "".join(chr(65 + i) for i in range(26) if mask & (1 << i))
    return included if len(included) == 1 else f"[{included}]"


class CleavageRule:
    """A residue-pair cleavage rule (`K*,R*,!*P`), as the engine's `cleavage::CleavageRule`
    parses and applies it: a bond is cut when a positive pair matches and no `!` pair does,
    `*` matching any residue."""

    def __init__(self, text):
        self.text = text
        self.cut, self.never = [], []
        for raw in str(text).split(","):
            tok = raw.strip().upper()
            if not tok:
                continue
            neg = tok.startswith("!")
            pair = tok[1:] if neg else tok
            if len(pair) != 2 or any(not (c == "*" or "A" <= c <= "Z") for c in pair):
                raise SystemExit(f"cleavage rule pair {tok!r} must be two characters (residue "
                                 f"before and after the cut, '*' for any), optionally after '!'")
            side = tuple(None if c == "*" else c for c in pair)
            (self.never if neg else self.cut).append(side)
        if not self.cut:
            raise SystemExit(f"cleavage rule {text!r} has no pair that cuts")

        def _cut_raw(bi: int, ai: int) -> bool:
            before = chr(65 + bi) if bi < 26 else ""
            after = chr(65 + ai) if ai < 26 else ""
            return (
                any(self._matches(p, before, after) for p in self.cut)
                and not any(self._matches(p, before, after) for p in self.never)
            )

        self._table = tuple(tuple(_cut_raw(bi, ai) for ai in range(27)) for bi in range(27))
        after_masks: dict[int, int] = {}
        for bi in range(27):
            amask = 0
            row = self._table[bi]
            for ai in range(27):
                if row[ai]:
                    amask |= 1 << ai
            if amask:
                after_masks[amask] = after_masks.get(amask, 0) | (1 << bi)
        if after_masks:
            branches = [
                f"{_char_class_from_mask(bmask)}(?={_char_class_from_mask(amask)})"
                for amask, bmask in after_masks.items()
            ]
            self._site_re = re.compile("|".join(branches), re.DOTALL)
        else:
            self._site_re = None

    @staticmethod
    def _matches(pair, before, after):
        return (pair[0] is None or pair[0] == before) and (pair[1] is None or pair[1] == after)

    def cuts(self, before, after):
        return self._table[_res_idx(before)][_res_idx(after)]

    def sites(self, seq):
        """The engine's `CleavageRule::sites`: cut positions with both protein ends."""
        n = len(seq)
        out = [0]
        if self._site_re is not None and n > 1:
            out.extend(m.end() for m in self._site_re.finditer(seq))
        if out[-1] != n:
            out.append(n)
        return out


def cleavage_rule(enzyme="trypsin_p", rule_text=None):
    """The rule an occurrence must satisfy, or None for any occurrence (also for a rule that
    cuts every bond, `**`)."""
    if rule_text:
        rule = CleavageRule(rule_text)
        return None if (not rule.never and (None, None) in rule.cut) else rule
    if enzyme in (None, "any"):
        return None
    if enzyme not in ENZYME_RULES:
        raise SystemExit(f"--enzyme {enzyme!r}: not a preset ({', '.join(ENZYME_RULES)}, any)")
    return None if enzyme == "non_specific" else CleavageRule(ENZYME_RULES[enzyme])


def _record_hit(il_hits, k: str, ri: int, starts: bool) -> None:
    lst = il_hits.get(k)
    if lst is None:
        il_hits[k] = [(ri, starts)]
    elif lst[-1][0] == ri:
        if starts and not lst[-1][1]:
            lst[-1] = (ri, True)
    else:
        lst.append((ri, starts))


def map_sequences(sequences, records, met_excision=True, rule=None):
    """Where each stripped sequence occurs in the FASTA, up to I/L.

    `sequences`: iterable of stripped sequences. `records`: [(key, sequence)] of the FASTA.
    Returns {sequence: [(record index, starts_protein)]}, the records in FASTA order, each
    once, `starts_protein` true when one of the occurrences in that record starts the
    protein (position 0, or position 1 after an initiator `M` when `met_excision`).

    With a cleavage `rule`, only a specific occurrence counts: it starts at a protein start
    (position 0, or 1 after an initiator `M`) or a cut of the rule, and ends at the protein
    end or a cut, which is what the engine's digest produces at some number of missed
    cleavages.

    Exact and exhaustive: deduplicates I/L isomers once, then enumerates cleavage-bounded
    spans when `rule` is set, exact-length sets for small length spans (e.g. HLA), or exact
    short-length sets plus a fixed 7-mer prefix index for wide non-specific length spans.
    """
    by_il: dict[str, str | list[str]] = {}
    seen_s: set[str] = set()
    for s in sequences:
        if not s or s in seen_s:
            continue
        seen_s.add(s)
        k = il_key(s)
        prev = by_il.get(k)
        if prev is None:
            by_il[k] = s
        elif isinstance(prev, str):
            by_il[k] = [prev, s]
        else:
            prev.append(s)
    del seen_s
    if not by_il:
        return {}

    il_hits: dict[str, list[tuple[int, bool]]] = {}
    if rule is not None:
        valid_lens = {len(k) for k in by_il}
        min_len = min(valid_lens)
        max_len = max(valid_lens)
        for ri, (_, protein) in enumerate(records):
            n = len(protein)
            if n < min_len:
                continue
            p = il_key(protein)
            ends = rule.sites(protein)
            met_start = met_excision and n > 1 and protein[:1] == "M"
            starts_list = ends[:-1]
            if met_start and (len(ends) < 2 or ends[1] != 1):
                starts_list.insert(1, 1)
            ei = 0
            n_ends = len(ends)
            for start in starts_list:
                min_end = start + min_len
                max_end = start + max_len
                while ei < n_ends and ends[ei] < min_end:
                    ei += 1
                j = ei
                is_start = start == 0 or (met_start and start == 1)
                while j < n_ends:
                    end = ends[j]
                    if end > max_end:
                        break
                    if (end - start) in valid_lens:
                        sub = p[start:end]
                        if sub in by_il:
                            _record_hit(il_hits, sub, ri, is_start)
                    j += 1
    else:
        by_len: dict[int, set[str]] = {}
        for k in by_il:
            by_len.setdefault(len(k), set()).add(k)
        if len(by_len) <= 16:
            by_len_items = [(L, sset, sset.__contains__) for L, sset in sorted(by_len.items())]
            for ri, (_, protein) in enumerate(records):
                n = len(protein)
                if n == 0:
                    continue
                p = il_key(protein)
                met_start = met_excision and n > 1 and protein[:1] == "M"
                for L, _, contains in by_len_items:
                    if n < L:
                        break
                    for pos in range(n - L + 1):
                        sub = p[pos:pos + L]
                        if contains(sub):
                            _record_hit(il_hits, sub, ri, pos == 0 or (met_start and pos == 1))
        else:
            short_items = [
                (L, sset, sset.__contains__) for L, sset in sorted(by_len.items()) if L < 7
            ]
            long_by_prefix: dict[str, str | list[str]] = {}
            for k in by_il:
                if len(k) >= 7:
                    pref = k[:7]
                    prev = long_by_prefix.get(pref)
                    if prev is None:
                        long_by_prefix[pref] = k
                    elif isinstance(prev, str):
                        long_by_prefix[pref] = [prev, k]
                    else:
                        prev.append(k)
            get_pref = long_by_prefix.get
            for ri, (_, protein) in enumerate(records):
                n = len(protein)
                if n == 0:
                    continue
                p = il_key(protein)
                met_start = met_excision and n > 1 and protein[:1] == "M"
                for L, _, contains in short_items:
                    if n < L:
                        break
                    for pos in range(n - L + 1):
                        sub = p[pos:pos + L]
                        if contains(sub):
                            _record_hit(il_hits, sub, ri, pos == 0 or (met_start and pos == 1))
                if n >= 7 and long_by_prefix:
                    for pos in range(n - 6):
                        cands = get_pref(p[pos:pos + 7])
                        if cands is None:
                            continue
                        is_start = pos == 0 or (met_start and pos == 1)
                        if isinstance(cands, str):
                            if p.startswith(cands, pos):
                                _record_hit(il_hits, cands, ri, is_start)
                        else:
                            for k in cands:
                                if p.startswith(k, pos):
                                    _record_hit(il_hits, k, ri, is_start)

    hits = {}
    for k, lst in il_hits.items():
        val = by_il[k]
        if isinstance(val, str):
            hits[val] = lst
        else:
            for s in val:
                hits[s] = list(lst)
    return hits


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


def _target_proteins_factored(peptidoforms, records, key_kind="header", n_term_mods=("Acetyl",),
                              met_excision=True, rule=None):
    codes, uniq = pd.factorize(pd.Series(peptidoforms).astype(str), sort=False)
    uniq_list = uniq.tolist()
    seq_of = {p: stripped(p) for p in uniq_list}
    hits = map_sequences(seq_of.values(), records, met_excision, rule)
    names = [protein_key(key, key_kind) for key, _ in records]
    n_term_mods = set(n_term_mods)
    uniq_prot = np.empty(len(uniq_list), dtype=object)
    used = set()
    for idx, p in enumerate(uniq_list):
        occ = hits.get(seq_of[p], [])
        if n_term_group(p) in n_term_mods:
            occ = [o for o in occ if o[1]]
        joined = []
        for ri, _ in occ:
            name = names[ri]
            if name not in joined:
                joined.append(name)
            used.add(ri)
        uniq_prot[idx] = ";".join(joined)
    return codes, uniq_prot, len(used)


def target_proteins(peptidoforms, records, key_kind="header", n_term_mods=("Acetyl",),
                    met_excision=True, rule=None):
    """The new protein string of each target peptidoform, '' for one the FASTA does not
    contain (or, for a protein N-terminal group, does not contain at a protein start).

    Returns (proteins as a list aligned with `peptidoforms`, the number of distinct
    FASTA records any of them matched)."""
    codes, uniq_prot, n_used = _target_proteins_factored(
        peptidoforms, records, key_kind, n_term_mods, met_excision, rule
    )
    return uniq_prot[codes].tolist(), n_used


def annotation_table(records_path, key_kind):
    """The FASTA's annotations keyed by the protein name the remap writes."""
    rows = fasta_annotations(records_path)
    if key_kind == "header":
        return rows
    out = {}
    for key, row in rows.items():
        out.setdefault(protein_key(key, key_kind), row)
    return out


def remap_precursors(prec, fasta, unmapped="drop", key_kind="header", n_term_mods=("Acetyl",),
                     met_excision=True, rule=None, log=print):
    """`prec` (a precursor table, targets and optionally decoys) mapped to `fasta`.

    Returns (the remapped table, a boolean keep mask over the input rows, a summary dict).
    The returned table is `prec[keep]` with `protein` and the annotation columns rewritten;
    its `candidate_id` is not yet renumbered."""
    if unmapped not in ("drop", "keep"):
        raise ValueError(f"unmapped must be drop or keep, not {unmapped!r}")
    records = read_fasta(fasta)
    if not records:
        raise SystemExit(f"{fasta}: no FASTA records")
    label = prec["label"].astype(str).to_numpy()
    is_t = label == "target"
    is_d = label == "decoy"
    t_idx = np.flatnonzero(is_t)
    t_codes, uniq_prot, n_records = _target_proteins_factored(
        prec["peptidoform"].iloc[t_idx], records, key_kind, n_term_mods, met_excision, rule
    )
    uniq_mapped = uniq_prot != ""
    mapped = uniq_mapped[t_codes]
    uniq_has_semi = np.array([";" in p for p in uniq_prot], dtype=bool)
    shared = int((uniq_mapped & uniq_has_semi)[t_codes].sum())
    uniq_out_prot = np.where(uniq_mapped, uniq_prot, UNASSIGNED)
    p_codes_u, uniq_p_strs_idx = pd.factorize(uniq_out_prot, sort=False)
    uniq_p_strs = uniq_p_strs_idx.tolist()
    t_pcode = p_codes_u[t_codes]
    del uniq_prot, uniq_mapped, uniq_has_semi, uniq_out_prot, p_codes_u, uniq_p_strs_idx, t_codes

    changed = 0
    old_prot_col = prec["protein"]
    mapped_pos = np.flatnonzero(mapped)
    uniq_p_arr = np.asarray(uniq_p_strs, dtype=object)
    for start in range(0, len(mapped_pos), 1_000_000):
        sl = mapped_pos[start:start + 1_000_000]
        old_c = old_prot_col.iloc[t_idx[sl]].astype(str).to_numpy()
        new_c = uniq_p_arr[t_pcode[sl]]
        changed += int((old_c != new_c).sum())
    del mapped_pos, old_prot_col, uniq_p_arr

    keep = np.ones(len(prec), dtype=bool)
    if unmapped == "drop":
        keep[t_idx[~mapped]] = False

    prot_cats = list(uniq_p_strs)
    cat_to_id = {s: i for i, s in enumerate(prot_cats)}
    row_pcode = np.full(len(prec), -1, dtype=np.int32)
    row_pcode[t_idx] = t_pcode.astype(np.int32)

    # Decoys: their target's new protein, by (peptidoform_id, charge), else lazily by base peptide.
    n_decoy_pair = n_decoy_base = n_decoy_orphan = 0
    d_idx = np.flatnonzero(is_d)
    if len(d_idx):
        pfid = prec["peptidoform_id"].to_numpy(dtype=np.int64)
        charge = prec["charge"].to_numpy(dtype=np.int64)
        t_keys = _pack_pair_keys(pfid[t_idx], charge[t_idx])
        d_keys = _pack_pair_keys(pfid[d_idx], charge[d_idx])
        order = np.argsort(t_keys, kind="mergesort")
        t_keys_s = t_keys[order]
        t_pos_s = order
        pos = np.searchsorted(t_keys_s, d_keys, side="left")
        in_bounds = pos < len(t_keys_s)
        pair_hit = np.zeros(len(d_idx), dtype=bool)
        if in_bounds.any():
            pair_hit[in_bounds] = t_keys_s[pos[in_bounds]] == d_keys[in_bounds]
        del t_keys, d_keys, t_keys_s, order, in_bounds, pfid, charge

        if pair_hit.any():
            n_decoy_pair = int(pair_hit.sum())
            matched_t_pos = t_pos_s[pos[pair_hit]]
            matched_t_row = t_idx[matched_t_pos]
            d_paired = d_idx[pair_hit]
            t_is_kept = keep[matched_t_row]
            keep[d_paired[~t_is_kept]] = False
            if t_is_kept.any():
                matched_tc = t_pcode[matched_t_pos[t_is_kept]]
                decoy_code_of_tcode = np.full(len(uniq_p_strs), -1, dtype=np.int32)
                for tc in np.unique(matched_tc):
                    tc_i = int(tc)
                    dp = "DECOY_" + uniq_p_strs[tc_i]
                    cid_p = cat_to_id.get(dp)
                    if cid_p is None:
                        cid_p = len(prot_cats)
                        prot_cats.append(dp)
                        cat_to_id[dp] = cid_p
                    decoy_code_of_tcode[tc_i] = cid_p
                row_pcode[d_paired[t_is_kept]] = decoy_code_of_tcode[matched_tc]
                del matched_tc, decoy_code_of_tcode
            del matched_t_pos, matched_t_row, d_paired, t_is_kept

        unmatched_pos = np.flatnonzero(~pair_hit)
        if len(unmatched_pos):
            base = prec["base_peptide_id"].to_numpy(dtype=np.int64)
            needed_bases = set(base[d_idx[unmatched_pos]].tolist())
            by_base = {}
            for k, i in enumerate(t_idx):
                if keep[i]:
                    b = int(base[i])
                    if b in needed_bases:
                        lst = by_base.setdefault(b, [])
                        for tok in uniq_p_strs[int(t_pcode[k])].split(";"):
                            if tok not in lst:
                                lst.append(tok)
            for up in unmatched_pos:
                i = int(d_idx[up])
                toks = by_base.get(int(base[i]))
                if toks:
                    n_decoy_base += 1
                    # A base peptide mapped somewhere and left UNASSIGNED elsewhere (a protein
                    # N-terminal form) takes its mapped proteins.
                    real = [t for t in toks if t != UNASSIGNED] or toks
                    dp = "DECOY_" + ";".join(real)
                    cid_p = cat_to_id.get(dp)
                    if cid_p is None:
                        cid_p = len(prot_cats)
                        prot_cats.append(dp)
                        cat_to_id[dp] = cid_p
                    row_pcode[i] = cid_p
                else:
                    n_decoy_orphan += 1
                    keep[i] = False
            del base, needed_bases, by_base
        del pos, pair_hit, t_pos_s, unmatched_pos

    other_idx = np.flatnonzero(~(is_t | is_d))
    if len(other_idx):
        for i in other_idx:
            op = str(prec["protein"].iat[int(i)])
            cid_p = cat_to_id.get(op)
            if cid_p is None:
                cid_p = len(prot_cats)
                prot_cats.append(op)
                cat_to_id[op] = cid_p
            row_pcode[int(i)] = cid_p

    out = prec.loc[keep].copy()
    out["protein"] = pd.Categorical.from_codes(row_pcode[keep], categories=prot_cats)
    del row_pcode, t_pcode, uniq_p_strs, cat_to_id
    if out.empty or not (out["label"].astype(str) == "target").any():
        raise SystemExit(f"no target peptide of the library occurs in {fasta}; nothing to write")
    annotate_precursors(out, annotation_table(fasta, key_kind))

    summary = {
        "fasta": os.path.abspath(fasta),
        "fasta_records": len(records),
        "fasta_records_matched": int(n_records),
        "protein_key": key_kind,
        "cleavage_rule": rule.text if rule is not None else "any",
        "unmapped": unmapped,
        "targets_in": int(is_t.sum()),
        "targets_mapped": int(mapped.sum()),
        "targets_unmapped": int((~mapped).sum()),
        "targets_protein_changed": changed,
        "targets_shared": shared,
        "decoys_in": int(is_d.sum()),
        "decoys_paired_by_peptidoform": n_decoy_pair,
        "decoys_paired_by_base_peptide": n_decoy_base,
        "decoys_without_target": n_decoy_orphan,
        "rows_out": int(keep.sum()),
        "targets_out": int((out["label"].astype(str) == "target").sum()),
        "decoys_out": int((out["label"].astype(str) == "decoy").sum()),
    }
    log(f"remap: {summary['targets_mapped']} of {summary['targets_in']} target precursors map "
        f"to {summary['fasta_records_matched']} of {len(records)} proteins of {fasta} "
        f"({changed} with a changed protein, {shared} shared between proteins)")
    if summary["targets_in"] and summary["targets_mapped"] < 0.5 * summary["targets_in"]:
        log(f"remap: WARNING: fewer than half of the target precursors map under the cleavage "
            f"rule {summary['cleavage_rule']}; a library of another enzyme needs --enzyme (any "
            f"for a non-specific one)")
    if summary["targets_unmapped"]:
        what = "dropped with their decoys" if unmapped == "drop" else f"kept as {UNASSIGNED}"
        log(f"remap: {summary['targets_unmapped']} target precursors occur in no protein of the "
            f"FASTA; {what} (--unmapped)")
    if summary["decoys_in"]:
        log(f"remap: decoys take their target's proteins ({n_decoy_pair} paired by "
            f"peptidoform and charge, {n_decoy_base} by base peptide; {n_decoy_orphan} "
            f"without a kept target dropped)")
    log(f"remap: {summary['rows_out']} precursors out ({summary['targets_out']} targets, "
        f"{summary['decoys_out']} decoys)")
    return out, keep, summary


def _renumber(prec_in, keep):
    """Old candidate_id -> new contiguous id (-1 for a dropped row), as an array indexed by
    the old id."""
    old = prec_in["candidate_id"].astype(np.int64).to_numpy()
    lut = np.full(int(old.max()) + 1 if len(old) else 0, -1, dtype=np.int64)
    kept = old[keep]
    # Ids follow row order, so a kept row's new id is its rank among the kept rows.
    lut[kept] = np.arange(len(kept), dtype=np.int64)
    return lut


def rewrite_fragments(in_frag, out_frag, lut):
    """Stream the fragment table, keeping the rows of kept candidates with renumbered ids.
    Returns the number of rows written."""
    pf = pq.ParquetFile(in_frag, pre_buffer=False)
    schema = narrow_table(pf.schema_arrow.empty_table()).schema
    written = 0
    writer = pq.ParquetWriter(str(out_frag), schema, compression="snappy")
    try:
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, use_threads=False)
            cid = t.column("candidate_id").combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64)
            in_range = (cid >= 0) & (cid < len(lut))
            new = np.full(cid.size, -1, dtype=np.int64)
            if in_range.any():
                new[in_range] = lut[cid[in_range]]
            sel = new >= 0
            if not sel.any():
                del t, cid, in_range, new, sel
                pa.default_memory_pool().release_unused()
                continue
            t = t.filter(pa.array(sel))
            ci = t.schema.get_field_index("candidate_id")
            t = t.set_column(ci, t.schema.field(ci),
                             pa.array(new[sel].astype(np.uint32)).cast(t.schema.field(ci).type))
            writer.write_table(narrow_table(t).cast(schema))
            written += t.num_rows
            del t, cid, in_range, new, sel
            pa.default_memory_pool().release_unused()
    finally:
        writer.close()
        pf.close()
    return written


def remap_files(in_prec, in_frag, out_prec, out_frag, fasta, unmapped="drop",
                key_kind="header", n_term_mods=("Acetyl",), met_excision=True, rule=None,
                summary_path=None, log=print):
    """Remap the library at (in_prec, in_frag) to `fasta` and write it at (out_prec,
    out_frag). Returns the summary dict."""
    prec = read_parquet_df(in_prec)
    for c in ("candidate_id", "peptidoform", "label", "protein"):
        if c not in prec.columns:
            raise SystemExit(f"{in_prec}: not a MuMDIA precursor table (no {c!r} column)")
    n = len(prec)
    cid = prec["candidate_id"].astype(np.int64).to_numpy()
    if not np.array_equal(cid, np.arange(n)):
        raise SystemExit(f"{in_prec}: candidate_id is not the row-aligned range 0..{n}")
    has_annotation_columns(prec.columns)
    n_frag_in = pq.read_metadata(in_frag).num_rows
    n_frag_sum_in = int(prec["n_fragments"].sum()) if "n_fragments" in prec.columns else None
    cid_dtype = prec["candidate_id"].dtype
    out, keep, summary = remap_precursors(prec, fasta, unmapped, key_kind, n_term_mods,
                                          met_excision, rule, log)
    lut = _renumber(prec, keep)
    del prec
    gc.collect()
    pa.default_memory_pool().release_unused()
    out["candidate_id"] = lut[out["candidate_id"].astype(np.int64).to_numpy()].astype(cid_dtype)
    out = out.reset_index(drop=True)
    # Both tables are written and checked before either replaces its output: the output may be
    # the input, and a failure between the two must not leave renumbered fragments beside the
    # old precursor table.
    frag_tmp, prec_tmp = str(out_frag) + ".remap.tmp", str(out_prec) + ".remap.tmp"
    try:
        n_frag = rewrite_fragments(in_frag, frag_tmp, lut)
        del lut
        pa.default_memory_pool().release_unused()
        write_engine_parquet(out, prec_tmp)
        summary["fragments_out"] = int(n_frag)
        if n_frag_sum_in is not None and int(out["n_fragments"].sum()) != n_frag:
            # Only a disagreement the input did not already have is a remap error.
            if n_frag_sum_in == n_frag_in:
                raise RuntimeError(f"fragment rows: n_fragments sums to "
                                   f"{int(out['n_fragments'].sum())}, {n_frag} written")
        del out
        gc.collect()
        pa.default_memory_pool().release_unused()
        os.replace(frag_tmp, str(out_frag))
        os.replace(prec_tmp, str(out_prec))
    except BaseException:
        for tmp in (frag_tmp, prec_tmp):
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        raise
    retire_side_table(in_prec, out_prec)
    log(f"remap: {n_frag} fragment rows -> {out_frag}")
    if summary_path:
        with open(summary_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
    return summary


def parse_mods(value):
    return tuple(m.strip() for m in str(value).split(",") if m.strip())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("in_precursors")
    ap.add_argument("in_fragments")
    ap.add_argument("out_precursors")
    ap.add_argument("out_fragments")
    ap.add_argument("--fasta", required=True, help="the FASTA to map the peptides to")
    ap.add_argument("--unmapped", choices=["drop", "keep"], default="drop",
                    help="peptides the FASTA does not contain: drop them with their decoys "
                    "(default) or keep them as UNASSIGNED")
    ap.add_argument("--protein-key", choices=["header", "accession", "entry_name"],
                    default="header", help="the protein name written: the header's first word "
                    "(default, as `mumdia digest`), or its accession or entry name field")
    ap.add_argument("--protein-n-term-mods", default="Acetyl",
                    help="N-terminal modification groups that need a protein N-terminus "
                    "(comma-separated; '' for none)")
    ap.add_argument("--no-met-excision", action="store_true",
                    help="a protein N-terminal group maps at position 0 only, not after an "
                    "initiator Met")
    ap.add_argument("--enzyme", default="trypsin_p",
                    help="only occurrences this cleavage preset can produce count (default "
                    "trypsin_p; trypsin, lys_c, ..., or any for every occurrence)")
    ap.add_argument("--cleavage-rule", default=None,
                    help="a residue-pair rule instead of a preset, e.g. 'K*,R*,!*P'")
    ap.add_argument("--summary", default=None, help="also write the counts as JSON here")
    a = ap.parse_args(argv)
    if not os.path.isfile(a.fasta):
        raise SystemExit(f"--fasta {a.fasta}: no such file")
    remap_files(a.in_precursors, a.in_fragments, a.out_precursors, a.out_fragments, a.fasta,
                a.unmapped, a.protein_key, parse_mods(a.protein_n_term_mods),
                not a.no_met_excision, cleavage_rule(a.enzyme, a.cleavage_rule), a.summary)


if __name__ == "__main__":
    main(sys.argv[1:])
