#!/usr/bin/env python
"""Assert that an end-to-end fixture run produced what it should.

Paired with `ci/make_fixture_mzml.py`, which plants a known set of target
precursors, and with `ci/smoke.sh`, which runs the pipeline over them. This script
is the part that fails CI.

The assertions are deliberately of two kinds. Structural facts that are exactly
determined (spectrum counts, artifact presence, hash shape, schema versions) are
asserted exactly. Scientific outcomes (how many planted peptides come back) are
asserted as bands, because pinning them exactly would turn every legitimate
improvement in sensitivity into a red build. A band still catches the failures
that matter: a stage silently producing nothing, decoys leaking above threshold,
or recovery collapsing.

Usage:
    python ci/check_smoke.py --out-dir out --planted work/planted.json
    python ci/check_smoke.py --out-dir out --planted work/planted.json \\
        --compare-peptides out2/peptides.tsv    # determinism check
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

# Artifact schema versions frozen in mumdia-core/src/schema.rs. A bump here
# without a deliberate decision means an on-disk format changed silently, which is
# the thing artifact versioning exists to prevent.
EXPECTED_SCHEMA_VERSIONS = {
    "spectra_ms1": 1,
    "spectra_ms2": 1,
    "isolation_windows": 1,
    "ms2_to_ms1": 1,
    "peptides": 1,
    "peptidoforms": 1,
    "fragment_library_precursors": 1,
    "fragment_library_fragments": 2,
    "seed_psms": 1,
    # Written only under `rt_im_train.multihead_anchors = search` (smoke arm 5c checks it).
    "rt_bootstrap_anchors": 1,
    "run_windows": 1,
    "psms_extracted": 2,
    # 2 under the default `extract.chromatogram_schema = 2` (CHROMATOGRAMS_V2, the default
    # since 2026-09-27); 1 only under an explicit schema 1, which smoke arm 4e runs and
    # checks itself. Every run this script reads writes the default.
    "chromatograms": 2,
    "features": 2,
    "psms_competed": 4,
    "psms_scored": 4,
    "peptide_quant": 2,
    "protein_group_quant": 2,
    # Written only by `run-experiment` / `quant-lfq`, so it never appears in a
    # single-run manifest. Listed because this dict is the frozen record of
    # schema.rs, and the loop below only checks the schemas it actually sees.
    "lfq_maxlfq": 1,
    # Written only by a grouped run under `groups.pool_chromatograms = false`.
    "overlap_losers": 1,
}

BLAKE3_HEX = re.compile(r"^[0-9a-f]{64}$")

# features v2 and psms_competed v4 store every feature column as float32 except these,
# which compete or rescore read as float64 before narrowing (`F64_FEATURE_COLUMNS` in
# stages/features.rs), and the bookkeeping columns below. Frozen here for the same
# reason as the schema versions: a writer that went back to float64 would double the
# widest artifacts of the run without moving a single score, so nothing else notices.
F64_FEATURE_COLUMNS = {
    "charge", "n_matched_fragments", "unique_fragment_count",
    "peak_contested_frac", "contested_frac",
}
F64_BOOKKEEPING_COLUMNS = {"apex_rt", "elution_lo", "elution_hi", "precursor_mz", "prelim_score"}
# The whole of `NON_FEATURE_COLUMNS` in stages/features.rs, so a bookkeeping column that
# is not written today (`peptidoform_id`, `source`, `unique_evidence`) is never taken for
# a feature of the wrong width. tests/python/test_check_smoke_columns.py holds both sets
# to the Rust constants.
NON_FEATURE_COLUMNS = F64_BOOKKEEPING_COLUMNS | {
    "candidate_id", "peptidoform_id", "base_peptide_id", "peptidoform", "protein", "label",
    "peak_rank", "source", "unique_evidence",
}


class Checks:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.passed = 0

    def ok(self, condition: bool, message: str, detail: str = "") -> bool:
        suffix = f": {detail}" if detail else ""
        if condition:
            self.passed += 1
            print(f"  [ ok ] {message}{suffix}")
            return True
        self.failures.append(f"{message}{suffix}")
        print(f"  [FAIL] {message}{suffix}")
        return False

    def band(self, value: float, lo: float, hi: float, message: str) -> bool:
        return self.ok(lo <= value <= hi, f"{message} = {value} (expected {lo} to {hi})")


def strip_mods(peptidoform: str) -> str:
    """Residue letters only, matching `report.rs::strip`."""
    out, depth = [], 0
    for c in peptidoform.removeprefix("DECOY_"):
        if c in "[(":
            depth += 1
        elif c in "])":
            depth = max(0, depth - 1)
        elif depth == 0 and c.isalpha():
            out.append(c)
    return "".join(out)


# The columns the protein annotation table appends to every TSV, after all the others.
ANNOTATION_COLUMNS = ["protein_ids", "protein_names", "genes"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True, help="run output directory")
    ap.add_argument("--planted", required=True, help="manifest written by make_fixture_mzml.py")
    ap.add_argument("--compare-peptides", default=None, help="peptides.tsv from a second run")
    ap.add_argument("--min-recovery", type=float, default=0.60,
                    help="minimum fraction of planted stripped peptides in peptides.tsv")
    ap.add_argument("--max-decoy-fraction", type=float, default=0.02,
                    help="maximum decoy fraction among accepted PSMs at 1 percent")
    ap.add_argument("--experiment", default=None,
                    help="run-experiment output directory to assert as well")
    ap.add_argument("--experiment-named", default=None,
                    help="the --experiment run again without --run-names, on the same two "
                         "inputs (fixture.mzML, fixture_b.mzML), to assert the derived names")
    ap.add_argument("--plain-report", default=None,
                    help="the run's TSVs rewritten by `mumdia report` without protein "
                         "annotations")
    ap.add_argument("--library-columns-run", default=None,
                    help="a `run --lib-precursors` on a copy of the fixture library that "
                         "carries its protein annotations in its own columns (#299)")
    ap.add_argument("--library-bare-run", default=None,
                    help="the same run on the same library without annotation columns and "
                         "without a protein_annotations.parquet beside it")
    ap.add_argument("--annotated-report", default=None,
                    help="the run's TSVs rewritten by `mumdia report` from the scored "
                         "table in the run directory, which finds the annotations there")
    ap.add_argument("--loose-report", default=None,
                    help="the run's TSVs rewritten by `mumdia report --q 1`")
    ap.add_argument("--min-assertions", type=int, default=0,
                    help="fail if fewer than N assertions ran; keeps the count cited "
                         "in CHANGELOG.md and docs/19 from silently rotting, and "
                         "catches a guard block that stopped executing at all")
    a = ap.parse_args()

    out = Path(a.out_dir)
    planted = json.loads(Path(a.planted).read_text(encoding="utf-8"))
    c = Checks()

    # ---------------------------------------------------------------- artifacts
    print("artifacts and manifest")
    manifest_path = out / "manifest.json"
    if not c.ok(manifest_path.is_file(), "manifest.json exists"):
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    c.ok(bool(manifest.get("mumdia_version")), "manifest records mumdia_version",
         str(manifest.get("mumdia_version")))
    c.ok(BLAKE3_HEX.match(manifest.get("config_hash", "") or "") is not None,
         "manifest config_hash is a blake3 hex digest")
    c.ok(bool(manifest.get("config_json")), "manifest embeds the resolved config")

    # Source identity. A benchmark record is supposed to name the commit it came
    # from; before this the manifest could only say "0.1.0", which every build says.
    sha = manifest.get("git_sha", "")
    c.ok(bool(sha), "manifest records git_sha", sha)
    if sha == "unknown":
        print("  [note] git_sha is 'unknown': built without git available")
    else:
        c.ok(
            re.match(r"^[0-9a-f]{7,40}(-dirty)?$", sha) is not None,
            "git_sha looks like a short commit, optionally -dirty",
            sha,
        )
    c.ok(bool(manifest.get("commit_date")), "manifest records commit_date",
         str(manifest.get("commit_date")))
    args = manifest.get("cli_args", [])
    c.ok(len(args) > 1 and "run" in args,
         "manifest records the command line", f"{len(args)} arguments")

    # Hashed inputs: recording only a path does not tie a result to the bytes it
    # came from, because a path gets reused.
    inputs = manifest.get("inputs", {})
    for role in ("mzml", "fasta"):
        rec = inputs.get(role)
        if c.ok(rec is not None, f"manifest hashed the {role} input"):
            c.ok(BLAKE3_HEX.match(rec.get("content_hash", "") or "") is not None,
                 f"{role} input hash is a blake3 hex digest")
            c.ok(int(rec.get("bytes", 0)) > 0, f"{role} input records its size",
                 str(rec.get("bytes")))

    models = manifest.get("model_identities", {})
    for key in ("rt_predictor", "fragment_predictor", "rescorer", "feature_schema_id"):
        c.ok(key in models and bool(models[key]), f"manifest model_identities has {key}",
             str(models.get(key)))
    # The rescorer identity must be the one the scored artifact reports, because
    # `psms_scored.parquet.report.json` is the documented source of truth for what
    # actually ran; the configured enum is not.
    scored_report = json.loads(
        (out / "psms_scored.parquet.report.json").read_text(encoding="utf-8")
    )
    c.ok(models.get("rescorer") == scored_report.get("model_identity"),
         "manifest rescorer matches the scored artifact's model_identity",
         f"{models.get('rescorer')!r} vs {scored_report.get('model_identity')!r}")
    # Strict mode exists so an explicitly requested classifier cannot silently
    # become native_tda. The fixture asks for native_tda, so the assertion is that
    # the classifier that ran is the one requested, whatever it is.
    ran = scored_report.get("stats", {}).get("classifier")
    requested = scored_report.get("params", {}).get("classifier_requested", "")
    # The one recorded exception: too few decoys to train on (`rescore.min_train_decoys`),
    # where the rows are ranked by prelim_score and the report says so. The fixture's
    # window-gated decoys are that few.
    c.ok(ran in ("native_tda", "prelim_score_few_decoys", "prelim_score_no_training_signal"),
         "the classifier that ran is the configured one, or the recorded few-decoy ranking",
         str(ran))
    c.ok(requested.lower().replace("_", "") == "nativetda",
         "the scored report records which classifier was requested", str(requested))

    artifacts = manifest.get("artifacts", {})
    seen_schemas = {}
    for name, rec in sorted(artifacts.items()):
        path = out / Path(rec["path"]).name if not Path(rec["path"]).is_absolute() else Path(rec["path"])
        c.ok(BLAKE3_HEX.match(rec.get("content_hash", "") or "") is not None,
             f"{name}: content_hash is a blake3 hex digest")
        c.ok(int(rec.get("rows", 0)) > 0, f"{name}: rows > 0", str(rec.get("rows")))
        c.ok(bool(rec.get("producing_stage")), f"{name}: names its producing stage")
        seen_schemas[rec.get("schema_name")] = rec.get("schema_version")
    for schema, version in sorted(EXPECTED_SCHEMA_VERSIONS.items()):
        if schema in seen_schemas:
            c.ok(seen_schemas[schema] == version,
                 f"schema {schema} is v{version}", f"found v{seen_schemas[schema]}")

    # ----------------------------------------------------------- feature storage
    print("feature storage")
    for table in ("features.parquet", "psms_competed.parquet"):
        fields = {f.name: str(f.type) for f in pq.read_schema(out / table)}
        wrong = sorted(
            n for n, t in fields.items()
            if n not in NON_FEATURE_COLUMNS
            and t != ("double" if n in F64_FEATURE_COLUMNS else "float")
        )
        n_f32 = sum(1 for n, t in fields.items() if n not in NON_FEATURE_COLUMNS and t == "float")
        c.ok(not wrong and n_f32 > 0,
             f"{table} stores its feature columns as float32 except the f64 few",
             f"{n_f32} float32; wrong width: {', '.join(wrong[:5])}")
        c.ok(all(fields.get(n) == "double" for n in F64_BOOKKEEPING_COLUMNS),
             f"{table} keeps its bookkeeping columns as float64")
    frag_lib = out / "fragment_library_fragments.parquet"
    if frag_lib.is_file():
        fcols = {f.name: str(f.type) for f in pq.read_schema(frag_lib)}
        c.ok(
            fcols.get("mz") == "float" and "name" not in fcols and "cardinality" not in fcols,
            "fragment_library_fragments v2 stores mz as float32 without name or cardinality",
            str(fcols),
        )

    # ------------------------------------------------------------------- convert
    print("convert")
    opts = planted["options"]
    ms1 = pq.read_metadata(out / "spectra" / "spectra_ms1.parquet").num_rows
    ms2 = pq.read_metadata(out / "spectra" / "spectra_ms2.parquet").num_rows
    windows = pq.read_metadata(out / "spectra" / "isolation_windows.parquet").num_rows
    c.ok(ms1 == opts["cycles"], f"MS1 spectra = {opts['cycles']}", str(ms1))
    c.ok(ms2 == opts["cycles"] * opts["windows"],
         f"MS2 spectra = {opts['cycles'] * opts['windows']}", str(ms2))
    c.ok(windows == opts["windows"], f"isolation windows = {opts['windows']}", str(windows))
    # Retention time must arrive in seconds. `convert` multiplies mzdata's minutes
    # by 60; if that ever changes, every RT tolerance in the engine is wrong by 60x.
    rt = pq.read_table(out / "spectra" / "spectra_ms2.parquet", columns=["rt_seconds"]).column(0).to_pylist()
    c.ok(max(rt) <= planted["gradient_seconds"] * 1.05,
         "MS2 retention times are in seconds and within the gradient",
         f"max {max(rt):.1f} s vs gradient {planted['gradient_seconds']:.0f} s")

    # -------------------------------------------------------- RT calibration ran
    print("retention-time calibration")
    cal = json.loads((out / "cal.json").read_text(encoding="utf-8"))
    c.ok(cal.get("calibration_status") == "loess",
         "RT calibration fitted a LOESS rather than falling back to unbounded windows",
         str(cal.get("calibration_status")))
    c.ok(cal.get("method") == "loess", "cal.json records the method", str(cal.get("method")))
    c.ok(int(cal.get("n_train") or 0) >= 20,
         "RT calibration had enough anchors to fit", f"n_train = {cal.get('n_train')}")
    w_rt = cal.get("w_rt")
    c.ok(isinstance(w_rt, (int, float)) and w_rt > 0,
         "cal.json has a finite positive w_rt", str(w_rt))
    # The fixture plants retention time as an affine function of the library iRT
    # with jitter bounded at 1.5 s, so a correct calibration lands within a few
    # seconds. These residuals are in-sample and optimistic by construction (see
    # docs/08_rt_im_train.md); the assertion is a floor on sanity, not an estimate
    # of accuracy.
    resid = cal.get("rt_residual_abs_median_s")
    c.ok(isinstance(resid, (int, float)) and resid <= 5.0,
         "in-sample RT residual median <= 5 s on planted affine retention times",
         f"{resid} s")

    # ------------------------------------------------------------ FDR and recovery
    print("identifications")
    scored = pq.read_table(
        out / "psms_scored.parquet",
        columns=["peptidoform", "label", "peptide_q_value", "q_value"],
    ).to_pydict()
    at1 = [i for i, q in enumerate(scored["peptide_q_value"]) if q is not None and q <= 0.01]
    n_target = sum(1 for i in at1 if scored["label"][i] == "target")
    n_decoy = len(at1) - n_target
    c.ok(n_target > 0, "some targets are accepted at 1 percent peptide q", str(n_target))
    frac = n_decoy / max(1, len(at1))
    c.ok(frac <= a.max_decoy_fraction,
         f"decoy fraction at 1 percent <= {a.max_decoy_fraction}",
         f"{frac:.4f} ({n_decoy} of {len(at1)})")

    # No planted peptide may come back as a decoy identification: the decoys are
    # never planted, so a decoy at threshold means the labels or the null broke.
    planted_stripped = {strip_mods(p["peptidoform"]) for p in planted["planted"]}
    decoy_hits = {
        strip_mods(scored["peptidoform"][i]) for i in at1 if scored["label"][i] == "decoy"
    } & planted_stripped
    c.ok(not decoy_hits, "no planted sequence is accepted as a decoy", str(sorted(decoy_hits)[:5]))

    with (out / "peptides.tsv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    c.ok(len(rows) > 0, "peptides.tsv has rows", str(len(rows)))
    reported = {r["stripped_sequence"] for r in rows}
    recovered = planted_stripped & reported
    recovery = len(recovered) / max(1, len(planted_stripped))
    c.ok(recovery >= a.min_recovery,
         f"planted peptide recovery >= {a.min_recovery:.0%}",
         f"{recovery:.1%} ({len(recovered)} of {len(planted_stripped)})")
    c.ok(not any(r["precursor"].startswith("DECOY_") for r in rows),
         "peptides.tsv contains no decoy rows")

    # precursors.tsv: every target (peptidoform, charge) accepted on precursor_q, one row
    # each, with the peptide q of its base peptide read from the peptide's winning row.
    prec_path = out / "precursors.tsv"
    if c.ok(prec_path.is_file(), "run writes precursors.tsv"):
        with prec_path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            prec_rows = list(reader)
            prec_hdr = reader.fieldnames or []
        c.ok(prec_hdr == ["precursor", "stripped_sequence", "charge", "precursor_mz", "protein",
                 "protein_group", "q_value", "peptide_q_value", "protein_group_q_value",
                 "score", "apex_rt", "quantity",
                         "is_transferred", "transfer_q"] + ANNOTATION_COLUMNS,
             "precursors.tsv has the single-run columns and the protein annotations",
             "\t".join(prec_hdr))
        sp = pq.read_table(
            out / "psms_scored.parquet",
            columns=["peptidoform", "charge", "label", "precursor_q"],
        ).to_pydict()
        want = {
            (sp["peptidoform"][i], sp["charge"][i])
            for i in range(len(sp["label"]))
            if sp["label"][i] == "target" and sp["precursor_q"][i] is not None
            and sp["precursor_q"][i] <= 0.01
        }
        got = [(r["precursor"], int(r["charge"])) for r in prec_rows]
        c.ok(len(got) > 0 and len(got) == len(set(got)) and set(got) == want,
             "precursors.tsv holds exactly the targets at precursor_q <= 0.01, one row each",
             f"{len(got)} rows, {len(set(got))} distinct, {len(want)} expected")
        c.ok(not any(r["precursor"].startswith("DECOY_") for r in prec_rows),
             "precursors.tsv contains no decoy rows")
        prec_recovered = planted_stripped & {r["stripped_sequence"] for r in prec_rows}
        c.ok(len(prec_recovered) / max(1, len(planted_stripped)) >= a.min_recovery,
             f"planted peptide recovery in precursors.tsv >= {a.min_recovery:.0%}",
             f"{len(prec_recovered)} of {len(planted_stripped)}")
        # A precursor that is its peptide's winner carries the same peptide q in both files.
        pep_q_by_key = {(r["precursor"], r["charge"]): r["q_value"] for r in rows}
        shared = [r for r in prec_rows if (r["precursor"], r["charge"]) in pep_q_by_key]
        c.ok(len(shared) > 0 and all(
                r["peptide_q_value"] == pep_q_by_key[(r["precursor"], r["charge"])]
                for r in shared),
             "precursors.tsv peptide_q_value equals peptides.tsv q_value on shared rows",
             f"{len(shared)} shared rows")

    # ---------------------------------------------------------------------- quant
    print("quantification")
    pep_q = pq.read_table(
        out / "peptide_quant.parquet", columns=["quantity", "quant_status", "n_fragments_used"]
    ).to_pydict()
    quantified = [
        (q, n) for q, s, n in zip(pep_q["quantity"], pep_q["quant_status"], pep_q["n_fragments_used"])
        if s == "quantified"
    ]
    c.ok(len(quantified) > 0, "some peptides are quantified", str(len(quantified)))
    c.ok(all(q is not None and q > 0 for q, _ in quantified),
         "every quantified peptide has a positive finite quantity")
    c.ok(all(n >= 1 for _, n in quantified),
         "every quantified peptide used at least one fragment")
    # An unquantifiable identification must keep a null quantity, never a zero:
    # zero is a measurement, absence is not.
    zeros = [
        q for q, s in zip(pep_q["quantity"], pep_q["quant_status"]) if s != "quantified" and q == 0
    ]
    c.ok(not zeros, "unquantifiable rows are null, not zero", f"{len(zeros)} zero-valued rows")

    # Quantification must have used the IDENTIFICATION apex, not a re-detected one.
    #
    # `quant` records this and warns when the column is missing, because without it every
    # quantity is integrated around a re-detected apex that reproduces the identification
    # apex only about half the time. Nothing asserted it, so a schema change that dropped
    # `apex_rt` from the scored table would have made every quantity wrong while all the
    # other assertions here stayed green.
    qrep = json.loads((out / "peptide_quant.parquet.report.json").read_text(encoding="utf-8"))
    # The stage records these under `params`; fall back to the report root so a schema
    # move fails on the assertion rather than on a KeyError here.
    qstats = qrep.get("params", qrep)
    c.ok(qstats.get("apex_rt_column_present") is True,
         "quant used the identification apex, not a re-detected one",
         f"apex_rt_column_present={qstats.get('apex_rt_column_present')!r}")
    c.ok(int(qstats.get("candidates_with_scored_apex", 0)) > 0,
         "at least one candidate carried a scored apex into quant",
         str(qstats.get("candidates_with_scored_apex")))

    # ---------------------------------------------------------- protein annotations
    # A FASTA search writes the proteins' accessions, entry names and genes beside its
    # library and copies them into the run directory; the report appends them as three
    # columns after every other one. Nothing else changes: each annotated line is the
    # unannotated line plus three cells, and a standalone report of the run's scored table
    # finds the table beside it and reproduces the run's TSVs byte for byte.
    print()
    print("protein annotations")
    ann_path = out / "protein_annotations.parquet"
    if c.ok(ann_path.is_file(), "run copies protein_annotations.parquet into its directory"):
        ann = pq.read_table(ann_path).to_pydict()
        keys = ann["protein"]
        c.ok(keys == sorted(keys) and len(keys) == len(set(keys)) and len(keys) > 0,
             "the annotation table has one row per FASTA protein, ascending", str(len(keys)))
        c.ok(all(i == k.split("|")[1] and n == k.split("|")[2]
                 for k, i, n in zip(keys, ann["protein_ids"], ann["protein_names"])),
             "a UniProt header gives its accession and entry name",
             str(list(zip(keys, ann["protein_ids"], ann["protein_names"]))[:2]))
        man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        rec = man.get("artifacts", {}).get("protein_annotations", {})
        c.ok(rec.get("schema_version") == 1 and rec.get("rows") == len(keys),
             "the manifest records the annotation table", str(rec))

    def expected_cells(protein):
        members = [m for m in protein.split(";") if m.count("|") >= 2]
        ids = ";".join(dict.fromkeys(m.split("|")[1] for m in members))
        names = ";".join(dict.fromkeys(m.split("|")[2] for m in members))
        return [ids, names, ""]

    # The run's files, the experiment report at q 0.05 and the run's report at q 1, where
    # proteins.tsv has rows (no protein group of this fixture reaches q 0.05).
    report_dirs = [out]
    if a.experiment:
        report_dirs.append(Path(a.experiment).parent / "exp_report")
    if a.loose_report:
        report_dirs.append(Path(a.loose_report))
    checked = collections.Counter()
    for d in report_dirs:
        for name, key in (("peptides.tsv", "protein"), ("precursors.tsv", "protein"),
                          ("proteins.tsv", "protein_group")):
            if not (d / name).is_file():
                continue
            with (d / name).open(encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh, delimiter="\t")
                got = list(reader)
                hdr = reader.fieldnames or []
            checked[name] += len(got)
            c.ok(hdr[-3:] == ANNOTATION_COLUMNS,
                 f"{d.name}/{name} ends with the protein annotation columns",
                 "\t".join(hdr[-3:]))
            bad = [r for r in got if [r["protein_ids"], r["protein_names"], r["genes"]]
                   != expected_cells(r[key])]
            c.ok(not bad, f"{d.name}/{name}: every row carries its proteins' accessions and "
                 "entry names", str(bad[:1]))
    c.ok(all(checked[n] > 0 for n in ("peptides.tsv", "precursors.tsv", "proteins.tsv")),
         "the annotation cells were checked on rows of all three files", str(dict(checked)))
    def emptied(lines):
        """TSV lines with their three annotation cells emptied (the header kept)."""
        return lines[:1] + [ln.rsplit("\t", 3)[0] + "\t\t\t" for ln in lines[1:]]

    if a.plain_report:
        # Without annotations the three columns are still there, and empty (#299): one
        # layout whatever the library, and a warning instead of a silent gap.
        plain = Path(a.plain_report)
        for name in ("peptides.tsv", "precursors.tsv", "proteins.tsv"):
            mine = (out / name).read_text(encoding="utf-8").splitlines()
            other = (plain / name).read_text(encoding="utf-8").splitlines()
            c.ok(len(mine) == len(other) and emptied(mine) == other,
                 f"{name} without the annotation table is the annotated file with its three "
                 "last cells empty", f"{len(mine)} vs {len(other)} lines")
        log = (plain.parent / "report_plain.log")
        c.ok(log.is_file() and "no protein annotations" in log.read_text(encoding="utf-8"),
             "`mumdia report` without annotations warns that the columns are empty")
    if a.annotated_report:
        rep = Path(a.annotated_report)
        same = [n for n in ("peptides.tsv", "precursors.tsv", "proteins.tsv")
                if (rep / n).read_bytes() == (out / n).read_bytes()]
        c.ok(len(same) == 3, "`mumdia report --psms-scored` finds the annotation table beside "
             "the scored table and reproduces the run's TSVs", ", ".join(same))

    # ----------------------------------------------- protein annotations in the library
    # #299: a library carries its annotations in three optional precursor-table columns.
    # The same library with and without them must find and quantify the same, the first
    # filling the annotation cells from its columns, the second warning, recording the gap
    # in its manifest and leaving the cells empty.
    if a.library_columns_run and a.library_bare_run:
        print()
        print("protein annotations in the library")
        cols, bare = Path(a.library_columns_run), Path(a.library_bare_run)
        man_c = json.loads((cols / "manifest.json").read_text(encoding="utf-8"))
        man_b = json.loads((bare / "manifest.json").read_text(encoding="utf-8"))
        rec = man_c.get("artifacts", {}).get("protein_annotations", {})
        c.ok(rec.get("producing_stage") == "library-columns"
             and (cols / "protein_annotations.parquet").is_file(),
             "a library with annotation columns has them read and written into its output "
             "directory", str(rec.get("producing_stage")))
        c.ok("lib_annotations" not in man_c.get("inputs", {}),
             "the library's own columns are covered by its lib_precursors hash, not a second "
             "input", ", ".join(man_c.get("inputs", {})))
        c.ok("protein_annotations_missing" not in man_c,
             "an annotated library search records no annotation gap")
        log_c = (cols.parent / "run_lib_cols.log").read_text(encoding="utf-8")
        c.ok("from the library's own protein_ids, protein_names and genes columns" in log_c,
             "the search says where its annotations come from")
        checked = collections.Counter()
        for name, key in (("peptides.tsv", "protein"), ("precursors.tsv", "protein"),
                          ("proteins.tsv", "protein_group")):
            with (cols / name).open(encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh, delimiter="\t")
                got = list(reader)
                hdr = reader.fieldnames or []
            checked[name] += len(got)
            bad = [r for r in got if [r["protein_ids"], r["protein_names"], r["genes"]]
                   != expected_cells(r[key])]
            c.ok(hdr[-3:] == ANNOTATION_COLUMNS and not bad,
                 f"{name}: the library's columns fill every row's accessions and entry names",
                 str(bad[:1]))
        c.ok(checked["peptides.tsv"] > 0 and checked["precursors.tsv"] > 0,
             "the library run reported rows to check", str(dict(checked)))

        gap = man_b.get("protein_annotations_missing") or {}
        c.ok(gap.get("lib_precursors", "").endswith("lib_precursors.parquet")
             and "no protein annotations" in gap.get("warning", ""),
             "a library without annotations records the gap and its warning in the manifest",
             str(gap)[:160])
        c.ok(not (bare / "protein_annotations.parquet").exists()
             and "protein_annotations" not in man_b.get("artifacts", {}),
             "a library without annotations leaves no annotation table")
        log_b = (bare.parent / "run_lib_bare.log").read_text(encoding="utf-8")
        warns = [ln for ln in log_b.splitlines() if "WARN" in ln and "no protein annotations" in ln]
        c.ok(len(warns) >= 2, "it warns when the search starts and again at the report",
             f"{len(warns)} warning line(s)")
        for name in ("peptides.tsv", "precursors.tsv", "proteins.tsv"):
            a_lines = (cols / name).read_text(encoding="utf-8").splitlines()
            b_lines = (bare / name).read_text(encoding="utf-8").splitlines()
            c.ok(emptied(a_lines) == b_lines,
                 f"{name}: the same rows, the annotation cells empty without annotations",
                 f"{len(a_lines)} vs {len(b_lines)} lines")
        same = [n for n in ("psms_scored.parquet", "peptide_quant.parquet",
                            "protein_group_quant.parquet")
                if (cols / n).read_bytes() == (bare / n).read_bytes()]
        c.ok(len(same) == 3, "the annotation columns change no score, q value or quantity",
             ", ".join(same))

    # ---------------------------------------------------------------- determinism
    if a.compare_peptides:
        print("determinism")
        first = (out / "peptides.tsv").read_bytes()
        second = Path(a.compare_peptides).read_bytes()
        c.ok(first == second,
             "a second identical run produces a byte-identical peptides.tsv",
             f"{len(first)} vs {len(second)} bytes")

        # Whole-tree byte identity, not just the two rounded TSVs.
        #
        # `peptides.tsv` is presentation-rounded, so a nondeterministic quantity differing
        # in the fifth significant figure was invisible, and features.parquet /
        # chromatograms.parquet / psms_scored.parquet were never compared at all. Both runs
        # already write a manifest with a blake3 `content_hash` per artifact, so comparing
        # those maps upgrades a two-column check into every artifact the run produced --
        # which is what the determinism contract actually claims.
        other = Path(a.compare_peptides).parent / "manifest.json"
        mine = out / "manifest.json"
        if other.exists() and mine.exists():
            def hashes(path):
                # `artifacts` is a map keyed by logical name, each value an
                # ArtifactRecord carrying a blake3 `content_hash`.
                m = json.loads(path.read_text(encoding="utf-8"))
                arts = m.get("artifacts", {})
                items = arts.values() if isinstance(arts, dict) else arts
                return {
                    a_["logical_name"]: a_["content_hash"]
                    for a_ in items
                    if isinstance(a_, dict) and a_.get("content_hash")
                }

            h1, h2 = hashes(mine), hashes(other)
            c.ok(len(h1) > 0, "the manifest records per-artifact content hashes", str(len(h1)))
            c.ok(set(h1) == set(h2),
                 "both runs produced the same artifact set",
                 f"{len(h1)} vs {len(h2)}")
            differing = sorted(k for k in set(h1) & set(h2) if h1[k] != h2[k])
            c.ok(not differing,
                 "every artifact is byte-identical between the two runs",
                 ", ".join(differing) if differing else f"{len(h1)} artifacts")
        else:
            c.ok(False, "both runs wrote a manifest.json to compare",
                 f"mine={mine.exists()} other={other.exists()}")

    # --------------------------------------------------------------- experiment
    if a.experiment:
        print()
        print("run-experiment")
        exp = Path(a.experiment)
        em = exp / "experiment_manifest.json"
        c.ok(em.is_file(), "the experiment wrote experiment_manifest.json")
        if em.is_file():
            m = json.loads(em.read_text(encoding="utf-8"))
            c.ok(bool(m.get("git_sha")), "the experiment manifest records a git sha",
                 str(m.get("git_sha")))
            c.ok(len(m.get("inputs", {})) >= 2,
                 "it records an input per mzML plus the fasta", str(len(m.get("inputs", {}))))
            arts = m.get("artifacts", {})
            # This was the gap: the manifest listed output PATHS and nothing else, so
            # two experiment results could not be compared at all.
            c.ok(len(arts) >= 8,
                 "it records one artifact entry per output it wrote", str(len(arts)))
            ann = (m.get("experiment") or {}).get("protein_annotations")
            c.ok(bool(ann) and Path(ann).is_file() and Path(ann).parent == exp
                 and "protein_annotations" in arts,
                 "the experiment names and records its protein annotation table", str(ann))
            bad_hash = [k for k, v in arts.items() if not v.get("content_hash")]
            c.ok(not bad_hash, "every artifact record carries a content hash",
                 ", ".join(bad_hash))
            bad_rows = [k for k, v in arts.items() if int(v.get("rows", 0)) <= 0]
            c.ok(not bad_rows, "every artifact record carries a positive row count",
                 ", ".join(bad_rows))
            bad_schema = [k for k, v in arts.items()
                          if EXPECTED_SCHEMA_VERSIONS.get(v.get("schema_name"))
                          not in (None, v.get("schema_version"))]
            c.ok(not bad_schema, "every artifact record names a frozen schema version",
                 ", ".join(bad_schema))
            c.ok("lfq_maxlfq" in arts, "the cross-run LFQ table is recorded",
                 ", ".join(sorted(arts)[:4]))

        combined = exp / "scored_combined.parquet"
        c.ok(combined.is_file(), "the pooled rescore wrote scored_combined.parquet")
        per_run = [exp / r / "scored.parquet" for r in ("a", "b")]
        c.ok(all(p.is_file() for p in per_run),
             "the split wrote one scored table per run",
             ", ".join(str(p.exists()) for p in per_run))
        if combined.is_file() and all(p.is_file() for p in per_run):
            n_comb = pq.read_metadata(combined).num_rows
            n_split = [pq.read_metadata(p).num_rows for p in per_run]
            # A partition. `split_by_source` used to return Ok while dropping any row
            # whose `source` had no output table, and every per-run quantity was then
            # computed from a silently smaller population.
            c.ok(sum(n_split) == n_comb,
                 "the by-run split accounts for every pooled row",
                 f"{sum(n_split)} split vs {n_comb} pooled")
            # The two runs are byte-identical copies of one mzML, so a difference
            # between them is order dependence or state leaking across runs.
            c.ok(n_split[0] == n_split[1],
                 "identical input files give the two runs the same row count",
                 f"{n_split[0]} vs {n_split[1]}")
            src = pq.read_table(per_run[1], columns=["source"]).column(0).to_pylist()
            c.ok(all(s == 1 for s in src),
                 "run b's table contains only run b's PSMs",
                 f"{len(set(src))} distinct source values")

        for r in ("a", "b"):
            for name in ("peptide_quant.parquet", "protein_group_quant.parquet"):
                p = exp / r / name
                c.ok(p.is_file() and pq.read_metadata(p).num_rows > 0,
                     f"run {r} wrote a non-empty {name}",
                     str(p.exists()))
        lfq = exp / "lfq_maxlfq.parquet"
        c.ok(lfq.is_file() and pq.read_metadata(lfq).num_rows > 0,
             "the cross-run LFQ table is non-empty",
             str(pq.read_metadata(lfq).num_rows) if lfq.is_file() else "missing")
        # The size factors of the cross-run LFQ (`quant.normalisation_scope`, #275): one row
        # per run at the default scope `all`, no condition, and the scope in the manifest.
        sf = exp / "lfq_size_factors.tsv"
        if c.ok(sf.is_file(), "run-experiment writes lfq_size_factors.tsv"):
            lines = [r.split("\t") for r in sf.read_text(encoding="utf-8").splitlines()]
            c.ok(lines[0] == ["run", "condition", "size_factor", "n_features"]
                 and [r[:2] for r in lines[1:]] == [["a", ""], ["b", ""]]
                 and all(float(r[2]) > 0 for r in lines[1:]),
                 "lfq_size_factors.tsv has one row per run and no condition", str(lines))
            ln = ((m.get("experiment") or {}).get("lfq_normalisation") or {}) if em.is_file() else {}
            c.ok(ln.get("scope") == "all" and ln.get("method") == "median_ratio"
                 and str(ln.get("size_factors", "")).endswith("lfq_size_factors.tsv"),
                 "the manifest records the normalisation scope and the size-factor table",
                 str(ln))
        # The experiment-wide report: one peptides.tsv and one proteins.tsv at the
        # experiment root, selected on the experiment-wide q columns, with one quantity
        # column per run. There is deliberately no per-run TSV (the grouped q columns are
        # experiment-wide); the per-run unit is run_psm_q in the split tables.
        rep_pep, rep_prot = exp / "peptides.tsv", exp / "proteins.tsv"
        c.ok(rep_pep.is_file() and rep_prot.is_file(),
             "run-experiment writes the experiment-wide peptides.tsv and proteins.tsv")
        if rep_pep.is_file():
            hdr = rep_pep.read_text(encoding="utf-8").splitlines()[0].split("\t")
            # The two trailing columns are the acceptance basis of a match-between-runs
            # row (docs/29 #19); without MBR they read `false` and empty.
            c.ok(hdr == ["precursor", "stripped_sequence", "charge", "protein", "q_value",
                         "score", "n_runs", "quantity_a", "quantity_b", "is_transferred",
                         "transfer_q"] + ANNOTATION_COLUMNS,
                 "experiment peptides.tsv has the experiment-wide columns, one quantity "
                 "column per run and the transfer basis", "\t".join(hdr))
        # Rows are asserted on the standalone rewrite at q 0.05 (smoke.sh): the pooled
        # peptide-level q of this fixture cannot reach 1 percent, so the root pair is
        # legitimately header-only at the default threshold.
        rep05 = exp.parent / "exp_report" / "peptides.tsv"
        if c.ok(rep05.is_file(),
                "`mumdia report --experiment-dir` rewrote the experiment-wide report"):
            rows = rep05.read_text(encoding="utf-8").splitlines()[1:]
            c.ok(len(rows) > 0, "experiment peptides.tsv at q 0.05 has rows", str(len(rows)))
            # Two identical inputs: every reported precursor is identified in both runs.
            c.ok(all(r.split("\t")[6] == "2" for r in rows),
                 "identical inputs: every precursor is identified in both runs (n_runs = 2)")
            c.ok(all(r.split("\t")[7] != "" and r.split("\t")[8] != "" for r in rows),
                 "identical inputs: every precursor is quantified in both runs")
        if rep_prot.is_file():
            hdr = rep_prot.read_text(encoding="utf-8").splitlines()[0].split("\t")
            c.ok(hdr == ["protein_group", "q_value", "n_runs", "lfq_a", "lfq_b",
                         "is_transferred", "transfer_q"] + ANNOTATION_COLUMNS,
                 "experiment proteins.tsv has one LFQ column per run and the transfer "
                 "basis", "\t".join(hdr))
        for r in ("a", "b"):
            c.ok(not (exp / r / "peptides.tsv").exists(),
                 f"no per-run peptides.tsv under {r}: the grouped q is experiment-wide")
        # The experiment-wide precursors.tsv: selected on the experiment-wide precursor_q,
        # one row per precursor, n_runs on run_psm_q, the per-run quantity, the cross-run
        # normalised precursor quantity and the quantification recipe's normalised quantity.
        rep_prec = exp / "precursors.tsv"
        if c.ok(rep_prec.is_file(), "run-experiment writes the experiment-wide precursors.tsv"):
            hdr = rep_prec.read_text(encoding="utf-8").splitlines()[0].split("\t")
            c.ok(hdr == ["precursor", "stripped_sequence", "charge", "precursor_mz", "protein",
                 "protein_group", "q_value", "peptide_q_value", "protein_group_q_value",
                 "score", "n_runs", "quantity_a", "quantity_b",
                         "normalised_a", "normalised_b", "recipe_a", "recipe_b",
                         "is_transferred", "transfer_q"]
                 + ANNOTATION_COLUMNS,
                 "experiment precursors.tsv has the experiment-wide columns",
                 "\t".join(hdr))
            em_rep = (m.get("experiment", {}).get("report", {}) if em.is_file() else {})
            c.ok(em_rep.get("n_precursor_rows") ==
                 len(rep_prec.read_text(encoding="utf-8").splitlines()) - 1
                 and str(em_rep.get("precursors", "")).endswith("precursors.tsv"),
                 "the experiment manifest records precursors.tsv and its row count",
                 str({k: em_rep.get(k) for k in ("precursors", "n_precursor_rows")}))
        prec05 = exp.parent / "exp_report" / "precursors.tsv"
        if c.ok(prec05.is_file(),
                "`mumdia report --experiment-dir` rewrote the experiment-wide precursors.tsv"):
            rows = [r.split("\t") for r in prec05.read_text(encoding="utf-8").splitlines()[1:]]
            keys = [(r[0], int(r[2])) for r in rows]
            scored_for_quant = (m.get("experiment", {}).get("scored_for_quant")
                                if em.is_file() else None)
            want = set()
            if scored_for_quant:
                sp = pq.read_table(
                    scored_for_quant, columns=["peptidoform", "charge", "label", "precursor_q"]
                ).to_pydict()
                want = {
                    (sp["peptidoform"][i], sp["charge"][i])
                    for i in range(len(sp["label"]))
                    if sp["label"][i] == "target" and sp["precursor_q"][i] is not None
                    and sp["precursor_q"][i] <= 0.05
                }
            c.ok(len(keys) > 0 and len(keys) == len(set(keys)) and set(keys) == want,
                 "experiment precursors.tsv at q 0.05: one row per target at the "
                 "experiment-wide precursor_q",
                 f"{len(keys)} rows, {len(set(keys))} distinct, {len(want)} expected")
            c.ok(all(r[10] == "2" for r in rows),
                 "identical inputs: every precursor of precursors.tsv is identified in both runs")
            c.ok(all(r[11] != "" and r[12] != "" for r in rows),
                 "identical inputs: every precursor of precursors.tsv is quantified in both runs")

    # ---------------------------------------------------- run names from the inputs
    if a.experiment and a.experiment_named:
        print()
        print("run-experiment without --run-names")
        exp, named = Path(a.experiment), Path(a.experiment_named)
        names = ["fixture", "fixture_b"]
        m = json.loads((named / "experiment_manifest.json").read_text(encoding="utf-8"))
        ref = json.loads((exp / "experiment_manifest.json").read_text(encoding="utf-8"))
        e = m.get("experiment", {})
        c.ok(e.get("runs") == names,
             "the runs are named after their input files", str(e.get("runs")))
        ri = e.get("run_inputs") or []
        c.ok([(r.get("name"), r.get("source"), Path(str(r.get("input"))).name, r.get("converted"))
              for r in ri] == [("fixture", 0, "fixture.mzML", None),
                               ("fixture_b", 1, "fixture_b.mzML", None)],
             "the manifest maps each run name to its input (experiment.run_inputs)", str(ri))
        c.ok(m.get("config_hash") == ref.get("config_hash"),
             "the run naming is not part of the configuration hash")
        c.ok(all((named / n / "scored.parquet").is_file() for n in names)
             and not any((named / n).exists() for n in ("r0", "r1", "a", "b")),
             "each run's tables are in a folder of its name")
        same = [f for f in ("scored_combined.parquet", "lfq_maxlfq.parquet")
                if (exp / f).read_bytes() == (named / f).read_bytes()]
        same += [f"{n}/{t}" for n, r in zip(names, ("a", "b"))
                 for t in ("scored.parquet", "peptide_quant.parquet")
                 if (exp / r / t).read_bytes() == (named / n / t).read_bytes()]
        c.ok(len(same) == 6, "a name labels paths, not values: the tables are the explicitly "
             "named experiment's, byte for byte", ", ".join(same))
        hdr = (named / "peptides.tsv").read_text(encoding="utf-8").splitlines()[0].split("\t")
        c.ok(hdr[7:9] == ["quantity_fixture", "quantity_fixture_b"],
             "peptides.tsv has one quantity column per run name", "\t".join(hdr))
        hdr = (named / "proteins.tsv").read_text(encoding="utf-8").splitlines()[0].split("\t")
        c.ok(hdr[3:5] == ["lfq_fixture", "lfq_fixture_b"],
             "proteins.tsv has one LFQ column per run name", "\t".join(hdr))
        rr = named.parent / "exp_named_report"
        c.ok(all((rr / f).is_file() and (rr / f).read_bytes() == (named / f).read_bytes()
                 for f in ("peptides.tsv", "proteins.tsv")),
             "`mumdia report --experiment-dir` reproduces the derived-name report byte for byte")

    print()
    if c.failures:
        print(f"smoke check FAILED: {len(c.failures)} of {c.passed + len(c.failures)} assertions")
        for f in c.failures:
            print(f"  - {f}")
        return 1
    # A block of assertions can stop running without any of them failing: an early
    # `return`, a loop over an empty list, a file that is no longer written. The
    # output then reads as a pass. The floor is the only thing that notices.
    if a.min_assertions and c.passed < a.min_assertions:
        print(f"smoke check FAILED: {c.passed} assertions ran, at least "
              f"{a.min_assertions} expected.")
        print("  Either a guard block stopped executing, or coverage genuinely")
        print("  changed -- in which case update --min-assertions in ci/smoke.sh")
        print("  and the counts in CHANGELOG.md and docs/19_getting_started.md.")
        return 1
    print(f"smoke check OK: {c.passed} assertions passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
