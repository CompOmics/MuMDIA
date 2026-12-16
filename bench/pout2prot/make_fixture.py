#!/usr/bin/env python
"""Cases for the check of MuMDIA's Pout2Prot port against the Python package.

  python bench/pout2prot/make_fixture.py cases.json [--cases 2000] [--seeds 8]
  MUMDIA_BENCH_POUT2PROT=cases.json cargo test -p mumdia --lib -- --ignored pout2prot_matches_python

Needs `pip install pout2prot` (1.3.0 was used). Random peptide-protein graphs go through
`pout2prot.Analyzer.protein_grouping_analysis` with and without Occam's razor. The Python
iterates over sets of strings, so its Occam answer can depend on the hash seed: every case is
computed under several values of PYTHONHASHSEED, and an answer that differs between them is
written as null and skipped by the test. The port documents where it departs from the Python
(rust/mumdia/crates/mumdia/src/pout2prot.rs): removing duplicates of a removed protein in step 5
(which is what causes the Python's hash-seed dependence) and bounding combinations per group.

Output: a list of {"edges": [[peptide, protein], ...], "anti_occam": {"groups": [[protein,
...], ...], "subgroups": [...]}, "occam": the same or null}, all as indices.
"""
import argparse
import json
import os
import random
import subprocess
import sys


def graphs(n, rng):
    out = []
    while len(out) < n:
        n_prot, n_pep = rng.randint(2, 10), rng.randint(2, 12)
        density = rng.choice([0.15, 0.3, 0.5])
        edges = {(pep, prot) for prot in range(n_prot) for pep in range(n_pep) if rng.random() < density}
        # every protein and every peptide must occur, numbered densely
        prots = sorted({e[1] for e in edges})
        peps = sorted({e[0] for e in edges})
        if len(prots) < 2:
            continue
        out.append(sorted((peps.index(pep), prots.index(prot)) for pep, prot in edges))
    return out


def worker():
    from pout2prot.Analyzer import protein_grouping_analysis

    results = []
    for edges in json.load(sys.stdin):
        case = {}
        for key, occam in (("anti_occam", False), ("occam", True)):
            prot2pep, pep2prot = {}, {}
            for pep, prot in edges:
                prot2pep.setdefault(f"P{prot:03d}", set()).add(f"p{pep:03d}")
                pep2prot.setdefault(f"p{pep:03d}", set()).add(f"P{prot:03d}")
            groups, subgroups = protein_grouping_analysis(occam, prot2pep, pep2prot)
            norm = lambda d: sorted(sorted(int(x[1:]) for x in members) for members in d.values())  # noqa: E731
            case[key] = {"groups": norm(groups), "subgroups": norm(subgroups)}
        results.append(case)
    json.dump(results, sys.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cases", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--worker", action="store_true")
    a = ap.parse_args()
    cases = graphs(a.cases, random.Random(20261216))
    runs = []
    for seed in range(a.seeds):
        r = subprocess.run([sys.executable, __file__, "-", "--worker"], input=json.dumps(cases), capture_output=True,
                           text=True, check=True, env={**os.environ, "PYTHONHASHSEED": str(seed)})
        runs.append(json.loads(r.stdout))
    out, unstable = [], {"anti_occam": 0, "occam": 0}
    for i, edges in enumerate(cases):
        case = {"edges": edges}
        for key in ("anti_occam", "occam"):
            answers = [run[i][key] for run in runs]
            stable = all(x == answers[0] for x in answers)
            unstable[key] += not stable
            case[key] = answers[0] if stable else None
        out.append(case)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    print(f"{len(out)} cases under {a.seeds} hash seeds; seed-dependent: anti-Occam {unstable['anti_occam']}, Occam {unstable['occam']}")


if __name__ == "__main__":
    worker() if "--worker" in sys.argv else main()
