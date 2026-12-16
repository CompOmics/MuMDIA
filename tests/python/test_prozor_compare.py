"""Check the benchmark independently of either inference implementation."""

import gzip

import pytest

from bench.prozor.compare import compare, infer, read_report


def test_filters_and_membership(tmp_path):
    path = tmp_path / "report.tsv.gz"
    with gzip.open(path, "wt") as report:
        report.write(
            "Run\tStripped.Sequence\tProtein.Ids\tProtein.Group\tQ.Value\tGlobal.Q.Value\tPG.Q.Value\tGlobal.PG.Q.Value\n"
            "a\tp\tA;B\tA\t0.01\t0.01\t0.1\t0\n"
            "b\tp\tB;A\tA\t0\t0\t0.1\t0\n"
            "b\tq\tA\tA\t0\t0\t0\t0\n"
            "b\tr\tC\tC\t0\t0.1\t0\t0\n"
            "b\ts\tD\tD\t0.1\t0\t0\t0\n"
        )
    runs, edges, reference = read_report(path, "precursor")
    assert runs == {"a", "b"}
    assert edges == {("p", "A"), ("p", "B"), ("q", "A")}
    stats = compare(reference, dict.fromkeys("pq", frozenset("AB")))
    assert stats["same_members"] == stats["peptides_same_members"] == 0
    assert stats["same_peptide_sets"] == 1
    assert stats["peptides_same_set"] == 2
    assert set(read_report(path, "global_pg")[2]) == set("pqr")
    assert set(read_report(path, "strict")[2]) == {"q"}


def test_separate_subsumed_accessions_preserves_partition(monkeypatch):
    from subprocess import CompletedProcess

    def run(command, **kwargs):
        return CompletedProcess(command, 0, stdout="p\tB\tA\nq\tB\tA\nr\tC;D\t\n")

    monkeypatch.setattr("subprocess.run", run)
    winners, combined = infer("infer", {("p", "A"), ("p", "B"), ("q", "B"), ("r", "C"), ("r", "D")})
    assert winners["p"] == winners["q"] == frozenset("B")
    assert combined["p"] == combined["q"] == frozenset("AB")
    assert winners["r"] == combined["r"] == frozenset("CD")
    reference = {p: {group} for p, group in winners.items()}
    assert compare(reference, winners)["same_members_and_peptides"] == 2
    assert compare(reference, combined)["same_members_and_peptides"] == 1
    assert compare(reference, combined)["peptides_same_set"] == 3


def test_multiple_reference_assignments_are_counted_separately():
    a, b = frozenset("A"), frozenset("B")
    stats = compare({"p": {a}, "q": {a, b}, "r": {b}}, {"p": a, "q": b, "r": b})
    assert stats["ambiguous_peptides"] == 1
    assert stats["split_diann_groups"] == stats["merged_prozor_groups"] == 1
    assert stats["peptides_same_members"] == 2
    assert stats["peptides_same_set"] == 1


def test_missing_match_is_rejected(tmp_path):
    report = tmp_path / "input.tsv"
    report.write_text(
        "Run\tStripped.Sequence\tProtein.Ids\tProtein.Group\tQ.Value\tGlobal.Q.Value\n"
        "a\tp\t\tA\t0\t0\n"
    )
    with pytest.raises(ValueError, match="line 2"):
        read_report(report, "precursor")
