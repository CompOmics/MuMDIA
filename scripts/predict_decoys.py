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
from _lib_io import (FRAGMENT_SCHEMA, NTERM, embed_annotations,  # noqa: E402
                    normalize_fragment_table, open_library_writer, retire_side_table,
                    sort_fragments_by_candidate, strip_decoy, stripped, write_engine_parquet)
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
    t = prec[prec.label == "target"][["peptidoform_id", "charge", "candidate_id", "peptidoform"]]
    d = prec[prec.label == "decoy"][["peptidoform_id", "charge", "candidate_id", "peptidoform"]]
    return d.merge(t, on=["peptidoform_id", "charge"], how="left", suffixes=("", "_target"))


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
    prec = load_precursors(in_prec)
    check_reverse(prec)
    dec = prec[prec.label == "decoy"].drop_duplicates(["peptidoform", "charge"])
    # DIA-NN wants at least one fragment per entry; it replaces them with its prediction.
    want = np.zeros(int(prec.candidate_id.max()) + 1, dtype=bool)
    want[dec.candidate_id.to_numpy()] = True
    first = np.full(want.size, np.nan)
    pf = pq.ParquetFile(in_frag)
    for i in range(pf.metadata.num_row_groups):
        rg = pf.read_row_group(i, columns=["candidate_id", "mz"])
        cid = rg.column("candidate_id").to_numpy().astype(np.int64)
        mz = rg.column("mz").to_numpy()
        sel = want[cid] & np.isnan(first[cid])
        first[cid[sel]] = mz[sel]  # duplicates in one group: any of them is a valid placeholder
    with open(out, "w") as f:
        f.write("ModifiedPeptide\tStrippedPeptide\tPrecursorCharge\tPrecursorMz\tFragmentMz\t"
                "RelativeIntensity\tFragmentType\tFragmentSeriesNumber\tFragmentCharge\t"
                "ProteinId\tiRT\n")
        for cid, pform, z, mz in zip(dec.candidate_id, dec.peptidoform, dec.charge, dec.precursor_mz):
            frag_mz = first[cid] if np.isfinite(first[cid]) else mz
            f.write(f"{to_diann(pform)}\t{stripped(pform)}\t{z}\t{mz:.6f}\t{frag_mz:.6f}\t1\ty\t1\t1\t"
                    f"DECOYSET\t0\n")
    print(f"tsv: {len(dec)} decoy precursors -> {out}")


def merge(in_prec, in_frag, pred_prec, pred_frag, out_prec, out_frag):
    prec = load_precursors(in_prec)
    # The protein annotations travel in the precursor table's columns, decoys carrying their
    # targets' values, and are kept with every row below (`_lib_io.embed_annotations`).
    prec, _ = embed_annotations(prec, in_prec)
    pr = check_reverse(prec)
    pred = pd.read_parquet(pred_prec, columns=["candidate_id", "peptidoform", "charge"])
    pred = pred.assign(peptidoform=pred.peptidoform.map(strip_decoy)).drop_duplicates(
        ["peptidoform", "charge"])
    pr = pr.assign(key=pr.peptidoform.map(strip_decoy)).merge(
        pred.rename(columns={"candidate_id": "pred_id", "peptidoform": "key"}),
        on=["key", "charge"], how="left")
    missing = pr.pred_id.isna()
    drop = set(pr.candidate_id[missing]) | set(pr.candidate_id_target[missing].astype(np.int64))
    print(f"merge: {int((~missing).sum())} decoys predicted, {int(missing.sum())} not predicted "
          f"(dropped with their targets)")

    keep = prec[~prec.candidate_id.isin(drop)].sort_values("precursor_mz", kind="mergesort")
    keep = keep.reset_index(drop=True)
    o2n = np.full(int(prec.candidate_id.max()) + 1, -1, dtype=np.int64)
    o2n[keep.candidate_id.to_numpy().astype(np.int64)] = np.arange(len(keep))
    is_target = np.zeros(o2n.size, dtype=bool)
    is_target[keep.candidate_id[keep.label == "target"].to_numpy().astype(np.int64)] = True

    ok = pr[~missing]
    src = ok.pred_id.to_numpy().astype(np.int64)
    dst = o2n[ok.candidate_id.to_numpy().astype(np.int64)]
    # A prediction is normally used by one decoy; two decoys with the same sequence and
    # charge share it, so extra destinations are kept apart and written as copies.
    order = np.argsort(src, kind="mergesort")
    src, dst = src[order], dst[order]
    first_of = np.r_[True, src[1:] != src[:-1]]
    p2n = np.full(int(pred.candidate_id.max()) + 1, -1, dtype=np.int64)
    p2n[src[first_of]] = dst[first_of]
    extra = {}
    for s, d in zip(src[~first_of], dst[~first_of]):
        extra.setdefault(int(s), []).append(int(d))

    # Normalise onto the v2 fragment schema so merging legacy v1 targets with v2 predicted
    # decoys (or vice versa) works cleanly and always writes compact v2 output.
    counts = np.zeros(len(keep), dtype=np.int64)
    writer = open_library_writer(out_frag, FRAGMENT_SCHEMA)
    try:
        pf = pq.ParquetFile(in_frag)
        for i in range(pf.metadata.num_row_groups):
            rg = pf.read_row_group(i, columns=FRAGMENT_SCHEMA.names)
            cid = rg.column("candidate_id").to_numpy().astype(np.int64)
            sel = is_target[cid]
            if sel.any():
                part = rg.filter(pa.array(sel))
                new = o2n[cid[sel]]
                counts += np.bincount(new, minlength=counts.size)
                part = part.set_column(0, "candidate_id", pa.array(new.astype(np.uint32)))
                writer.write_table(normalize_fragment_table(part))
        pf = pq.ParquetFile(pred_frag)
        for i in range(pf.metadata.num_row_groups):
            rg = pf.read_row_group(i, columns=FRAGMENT_SCHEMA.names)
            cid = rg.column("candidate_id").to_numpy().astype(np.int64)
            inside = cid < p2n.size
            new = np.full(cid.size, -1, dtype=np.int64)
            new[inside] = p2n[cid[inside]]
            sel = new >= 0
            if sel.any():
                part = rg.filter(pa.array(sel))
                counts += np.bincount(new[sel], minlength=counts.size)
                part = part.set_column(0, "candidate_id", pa.array(new[sel].astype(np.uint32)))
                writer.write_table(normalize_fragment_table(part))
            if extra:
                hit = np.isin(cid, np.fromiter(extra, dtype=np.int64))
                for j in np.nonzero(hit)[0]:
                    row = rg.slice(int(j), 1)
                    for d in extra[int(cid[j])]:
                        counts[d] += 1
                        row2 = row.set_column(0, "candidate_id", pa.array([d], pa.uint32()))
                        writer.write_table(normalize_fragment_table(row2))
    finally:
        writer.close()

    if (counts == 0).any():
        sys.exit(f"{int((counts == 0).sum())} precursors have no fragments after the merge")
    keep["candidate_id"] = np.arange(len(keep), dtype=np.uint32)
    if "n_fragments" in keep.columns:
        keep["n_fragments"] = counts.astype(np.int32)
    if "predicted_im" in keep.columns:
        keep["predicted_im"] = keep["predicted_im"].astype(np.float32)
    write_engine_parquet(keep, out_prec)
    n = sort_fragments_by_candidate(out_frag)
    # A side table beside the output belongs to another library: this one carries its own.
    retire_side_table(in_prec, out_prec)
    print(f"merge: {len(keep)} precursors ({int((keep.label == 'decoy').sum())} decoys), "
          f"{n} fragments, dropped {len(drop)} precursors of unpredicted pairs")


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


def diann_mods(pforms, extra=()):
    """`UniMod:<id>,<mass>` declarations for DIA-NN: `extra` first, then every modification
    the peptidoforms carry, from the catalogue, once per accession.

    A name the catalogue lacks is refused here rather than by DIA-NN, which would only say
    that it cannot predict.
    """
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
    names = mods_in(pforms)
    unknown = [n for n in names if n not in TO_UNIMOD]
    if unknown:
        sys.exit(f"modification(s) outside the catalogue (scripts/_unimod.py): {unknown}")
    for uid in sorted({TO_UNIMOD[n] for n in names}):
        key = f"UniMod:{uid}"
        if key not in ids:
            ids.add(key)
            out.append(f"{key},{MASS_BY_NAME[NAME_BY_UNIMOD[uid]]:.6f}")
    return out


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
    tsv(a.in_prec, a.in_frag, lib_tsv)
    prec = pd.read_parquet(a.in_prec, columns=["peptidoform", "label"])
    decoys = prec.peptidoform[prec.label == "decoy"].unique()
    mods = diann_mods(decoys, a.diann_mod)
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
    if pq.ParquetFile(parquet).metadata.num_rows == 0:
        sys.exit(f"DIA-NN predicted no decoy spectra: {parquet} has 0 rows for {len(decoys)} "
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
    keep = a.keep_unimod or ",".join(str(TO_UNIMOD[n]) for n in mods_in(decoys))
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
