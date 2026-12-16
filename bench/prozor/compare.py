"""Compare the Rust infer example with a target-only DIA-NN TSV report, one experiment at a time."""

import argparse
import csv
import gzip
import json
import subprocess
from collections import defaultdict
from pathlib import Path


def read_report(path, mode):
    columns = {
        "precursor": ["Q.Value", "Global.Q.Value"],
        "global_pg": ["Q.Value", "Global.PG.Q.Value"],
        "strict": ["Q.Value", "Global.Q.Value", "PG.Q.Value", "Global.PG.Q.Value"],
    }[mode]
    edges = set()
    reference = defaultdict(set)
    runs = set()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(rows)
        run, sequence, proteins, group = map(
            header.index, ["Run", "Stripped.Sequence", "Protein.Ids", "Protein.Group"]
        )
        q = [header.index(name) for name in columns]
        decoy = header.index("Decoy") if "Decoy" in header else None
        for row in rows:
            if decoy is not None and row[decoy] != "0":
                raise ValueError("Use a target-only report")
            if not all(0 <= float(row[i]) <= 0.01 for i in q):
                continue
            peptide = row[sequence]
            matches = row[proteins].split(";")
            members = frozenset(row[group].split(";"))
            if not row[run] or not peptide or "" in matches or "" in members:
                raise ValueError(f"Missing run, peptide or protein at line {rows.line_num}")
            runs.add(row[run])
            edges.update((peptide, accession) for accession in matches)
            reference[peptide].add(members)
    if not edges:
        raise ValueError("No peptide-protein pairs passed the filters")
    return runs, edges, reference


def infer(binary, edges):
    pairs = "".join(f"{pep}\t{protein}\n" for pep, protein in sorted(edges))
    result = subprocess.run([binary], input=pairs, text=True, stdout=subprocess.PIPE, check=True)
    winners = {}
    all_members = {}
    for line in result.stdout.splitlines():
        peptide, selected, subsumed = line.split("\t")
        if peptide in winners:
            raise ValueError(f"Duplicate Rust assignment for {peptide}")
        winners[peptide] = frozenset(selected.split(";"))
        others = frozenset(subsumed.split(";")) if subsumed else frozenset()
        if not selected or winners[peptide] & others:
            raise ValueError(f"Invalid winner and subsumed sets for {peptide}")
        all_members[peptide] = winners[peptide] | others
    if winners.keys() != {pep for pep, _ in edges}:
        raise ValueError("Rust output does not cover exactly the input peptides")
    return winners, all_members


def compare(reference, inferred):
    # Keep every observed reference assignment. Only unambiguous peptides
    # enter the one-to-one peptide comparisons below.
    diann = defaultdict(set)
    prozor = defaultdict(set)
    splits = defaultdict(set)
    merges = defaultdict(set)
    for peptide, groups in reference.items():
        target = inferred[peptide]
        prozor[target].add(peptide)
        for group in groups:
            diann[group].add(peptide)
            splits[group].add(target)
            merges[target].add(group)

    unique = {pep: next(iter(ids)) for pep, ids in reference.items() if len(ids) == 1}
    same_peptides = {
        group for group, targets in splits.items()
        if len(targets) == 1 and diann[group] == prozor[next(iter(targets))]
    }
    return {
        "peptides": len(reference),
        "ambiguous_peptides": len(reference) - len(unique),
        "diann_groups": len(diann),
        "prozor_groups": len(prozor),
        "same_members": len(diann.keys() & prozor.keys()),
        "same_peptide_sets": len(same_peptides),
        "same_members_and_peptides": sum(diann[g] == prozor[g] for g in diann.keys() & prozor.keys()),
        "peptides_same_members": sum(inferred[pep] == ids for pep, ids in unique.items()),
        "peptides_same_set": sum(ids in same_peptides for ids in unique.values()),
        "split_diann_groups": sum(len(v) > 1 for v in splits.values()),
        "merged_prozor_groups": sum(len(v) > 1 for v in merges.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--filter", choices=["precursor", "global_pg", "strict"], default="precursor")
    parser.add_argument("--check-python", action="store_true")
    args = parser.parse_args()
    runs, edges, reference = read_report(args.report, args.filter)
    winners, all_members = infer(args.binary.resolve(), edges)
    if args.check_python:
        from prozor.inference.greedy import greedy_parsimony

        for subsume, observed in [(False, winners), (True, all_members)]:
            expected = {
                pep: frozenset(group.proteins)
                for group in greedy_parsimony(edges, subsume=subsume)
                for pep in group.peptides
            }
            if observed != expected:
                raise ValueError(f"Rust and Python assignments differ for {subsume=}")
    print(json.dumps({
        "runs": sorted(runs),
        "filter": args.filter,
        "winners": compare(reference, winners),
        "all_members": compare(reference, all_members),
    }))


if __name__ == "__main__":
    main()
