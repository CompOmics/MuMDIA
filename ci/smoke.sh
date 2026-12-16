#!/usr/bin/env bash
# End-to-end smoke test on the generated fixture. Run by CI, and runnable locally.
#
#   ci/smoke.sh [work_dir]
#
# Needs: a built `mumdia` binary (found automatically, or set MUMDIA_BIN) and a
# Python with pyarrow. No sidecar (arm 5c stands a stub in for the DeepLC worker), no
# network, no data file in the repository: the
# fixture is generated from `test_data/fixture.fasta` and from the library the
# engine itself builds out of it, so the planted peaks cannot disagree with the
# engine's mass model.
#
# What it covers that the Rust suite does not: mzML parsing (`convert`), the
# `digest -> peptidoforms -> predict-frag` library build, the `run` orchestrator
# and its manifest, RT calibration on real anchors, and `quant` and `report`
# writing files. The Rust integration test builds its inputs in process and starts
# at `extract`, so none of that was exercised before.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
work="${1:-${TMPDIR:-/tmp}/mumdia_smoke}"
cfg="configs/examples/native.json"

# Locate the release binary.
#
# The CARGO-REPORTED target directory comes first, because a redirected
# `build.target-dir` -- which `.cargo/config.toml.example` documents, to keep build
# artifacts out of a synced folder -- means `rust/mumdia/target/` can still hold a
# months-old binary from before the redirect. Not hypothetical: that is exactly how a
# writer/reader mismatch (convert moved to LargeList, spectra.rs still downcast to
# List) passed here and failed in CI. An in-tree path that shadows the real build
# output is worse than no path at all.
#
# `./mumdia` comes LAST, for the release archive, where the binary sits beside
# `ci/` and there is no cargo and no `rust/` tree. In a source checkout it would be
# a stray copy of unknown age, which is why it does not come first.
find_bin() {
    if [ -n "${MUMDIA_BIN:-}" ]; then echo "$MUMDIA_BIN"; return; fi
    target=""
    if command -v cargo > /dev/null 2>&1; then
        # Run cargo from INSIDE the workspace, not with --manifest-path from the repo
        # root: cargo discovers `.cargo/config.toml` by walking up from the CURRENT
        # DIRECTORY, not from the manifest, so from the root it reports the in-tree
        # `target/` and misses the redirect entirely. That is the bug this whole
        # function exists to avoid, so getting it wrong here defeats the point.
        target=$( (cd rust/mumdia && cargo metadata --format-version 1 --no-deps 2>/dev/null) \
                 | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])' \
                 2>/dev/null || true)
    fi
    for cand in \
        "${target:+$target/release/mumdia}" \
        "${target:+$target/release/mumdia.exe}" \
        rust/mumdia/target/release/mumdia \
        rust/mumdia/target/release/mumdia.exe \
        ./mumdia \
        ./mumdia.exe
    do
        [ -n "$cand" ] && [ -x "$cand" ] && { echo "$cand"; return; }
    done
    command -v mumdia || { echo "no mumdia binary found; set MUMDIA_BIN" >&2; exit 2; }
}

# Before find_bin, which shells out to it.
PY="${PYTHON:-python}"
BIN="$(find_bin)"
echo "=== smoke: binary $BIN"
"$BIN" --version
rm -rf "$work"
mkdir -p "$work"
# The fixture plants targets into otherwise empty spectra, so a decoy can match only by
# coincidence and has almost no window-summed evidence. At the default window-mean 0.6 no
# fixture decoy passes and rescore refuses a decoy-free pool (real runs pass tens of
# thousands). At 0.5 three pass: the smoke then runs the default gate mode AND the
# few-decoy path of rescore (`rescore.min_train_decoys`: ranked by prelim_score, plain
# target-decoy competition), which a real very small or very clean run can also reach.
"$PY" - "$cfg" "$work/smoke_native.json" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1]))
c.setdefault("extract", {}).update({"gate_mode": "window_mean", "gate_min_score": 0.5})
json.dump(c, open(sys.argv[2], "w"), indent=2)
PYEOF
cfg="$work/smoke_native.json"
# The default caches (`"auto"`, `mumdia::cache`) live in the user's cache directory, where
# they would carry a library or a DeepLC projection from one smoke run, or from a
# developer's own searches, into the next. Every arm searches from scratch; arm 4a and the
# stub arm `seq` set a root of their own.
export MUMDIA_CACHE_DIR=off
# A library store leaves 10 GiB free on the cache's disk by default; a CI runner's
# temporary disk can have less, and the arm that stores must store.
export MUMDIA_CACHE_MIN_FREE_GB=0

# The engine must be able to say the configuration is runnable before we run it.
echo "=== smoke: doctor"
"$BIN" doctor --config "$cfg"

# 1. Library, standalone, so the fixture generator can read the exact masses the
#    engine will look for.
echo "=== smoke: build the fixture library"
"$BIN" digest --fasta test_data/fixture.fasta --out "$work/peptides.parquet" --config "$cfg"
"$BIN" peptidoforms --peptides "$work/peptides.parquet" --out "$work/peptidoforms.parquet" \
    --config "$cfg"
"$BIN" predict-frag --peptidoforms "$work/peptidoforms.parquet" \
    --out-precursors "$work/lib_prec.parquet" --out-fragments "$work/lib_frag.parquet" \
    --work-dir "$work/sidecar" --config "$cfg"

# 2. The mzML.
echo "=== smoke: generate the fixture mzML"
# --quiet rather than `| head -3`: truncating the generator's output closes its
# stdout early, and on a Windows console that surfaces as
# `OSError: [Errno 22] Invalid argument` during interpreter shutdown rather than as
# EPIPE, so the script exited 120 with no failing assertion to point at. It passed
# on Linux and locally and failed only on the CI Windows runner.
"$PY" ci/make_fixture_mzml.py \
    --precursors "$work/lib_prec.parquet" --fragments "$work/lib_frag.parquet" \
    --out "$work/fixture.mzML" --manifest "$work/planted.json" \
    --n-planted 160 --windows 8 --quiet

# 3. The full single-run orchestrator, from the FASTA, so digest runs inside `run`
#    as well and the library it builds is compared against the one the fixture was
#    generated from by construction.
#    `--retain all`: the arms below read this directory's intermediates (`peptides.parquet`,
#    the MS1 peak table, the full MS2 peaks for standalone stages), which the default tier
#    (`output.retain = evidence`) removes or thins. Arm 4 runs the default.
echo "=== smoke: run"
"$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" --retain all \
    --out-dir "$work/out" --config "$cfg" --threads 2

# 4. A second run into a fresh directory, to assert byte-level determinism. It passes no
#    `--retain`, so it is also the smoke's run of the DEFAULT tier, which must be `evidence`:
#    the manifest says so, the intermediates and the MS1 peak table are gone, the MS2 peak
#    table is thinned and marked, and every kept table is the `--retain all` run's, byte for
#    byte, under the same configuration hash.
echo "=== smoke: run again for determinism (the default tier, evidence)"
"$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" \
    --out-dir "$work/out2" --config "$cfg" --threads 2 > "$work/run2.log" 2>&1 \
    || { tail -20 "$work/run2.log"; exit 1; }
for f in psms_scored.parquet peptide_quant.parquet protein_group_quant.parquet features.parquet \
         chromatograms.parquet psms_extracted.parquet seed_psms.parquet run_windows.parquet \
         fragment_library_precursors.parquet fragment_library_fragments.parquet \
         spectra/isolation_windows.parquet peptides.tsv precursors.tsv proteins.tsv; do
    cmp -s "$work/out/$f" "$work/out2/$f" || { echo "the default tier changed or removed $f"; exit 1; }
done
"$PY" - "$work" <<'PYEOF'
import json, os, sys
import pyarrow.parquet as pq
w = sys.argv[1]
full, m = (json.load(open(f"{w}/{d}/manifest.json")) for d in ("out", "out2"))
assert "retention" not in full, "--retain all wrote a retention block"
r = m["retention"]
assert r["tier"] == "evidence" and r["second_pass"] is False, r
assert m["config_hash"] == full["config_hash"] and m["config_json"] == full["config_json"]
assert '"output"' not in json.dumps(m["config_json"]), "output.retain reached the canonical configuration"
removed = {f["path"] for f in r["removed"]}
for rel in ("peptides.parquet", "peptidoforms.parquet", "spectra/spectra_ms1.parquet"):
    assert rel in removed and not os.path.exists(f"{w}/out2/{rel}"), (rel, sorted(removed))
    assert os.path.exists(f"{w}/out/{rel}"), f"--retain all removed {rel}"
assert [f["path"] for f in r["thinned"]] == ["spectra/spectra_ms2.parquet"], r["thinned"]
meta = lambda d: pq.read_metadata(f"{w}/{d}/spectra/spectra_ms2.parquet")
assert meta("out2").metadata.get(b"mumdia.thinned") == b"apex_scans"
assert b"mumdia.thinned" not in meta("out").metadata and meta("out").num_rows == meta("out2").num_rows
print(f"    ok: the default tier is evidence: {len(removed)} files removed, 1 table thinned, "
      f"the kept tables and the configuration hash are the --retain all run's")
PYEOF

# 4p. `prescreen.tag_prefilter`: the database-free tag prefilter runs on the peptidoforms
#     before prediction, without retention times, and only its survivors are predicted; the
#     same run must still identify most planted peptides.
echo "=== smoke: tag prefilter before prediction"
"$PY" - "$cfg" "$work/prescreen.json" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1]))
c["prescreen"] = {"tag_prefilter": True}
json.dump(c, open(sys.argv[2], "w"), indent=2)
PYEOF
"$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" \
    --out-dir "$work/out_prescreen" --config "$work/prescreen.json" --threads 2 \
    > "$work/prescreen.log" 2>&1 || { tail -20 "$work/prescreen.log"; exit 1; }
grep -q "peptidoforms passed to prediction after the prediction prefilter" "$work/prescreen.log" \
    || { echo "the tag prefilter did not run before prediction"; exit 1; }
"$PY" - "$work/out_prescreen/peptides.tsv" "$work/planted.json" <<'PYEOF'
import csv, json, sys
got = {r["precursor"] for r in csv.DictReader(open(sys.argv[1]), delimiter="\t")}
want = {p["peptidoform"] for p in json.load(open(sys.argv[2]))["planted"]}
n = len(got & want)
print(f"tag prefilter: {n}/{len(want)} planted peptides identified")
assert n >= 100, n
PYEOF

# 4t. Protein N-terminal acetylation (`peptidoforms.variable_mods[].position =
#     "protein_n_term"`), on a FASTA of its own: five proteins begin with M (so the
#     Met-retained and the Met-excised first peptide both start a protein), GLTDEWQYNSAPVEK
#     is internal in one protein and the first peptide of another, and two proteins begin
#     with K (the peptide at position 1 follows a cleavage and does not start the protein).
#     The digest writes peptides v2 here and only here; every acetylated library form is a
#     protein N-terminal peptide, on targets and decoys alike; the planted acetylated
#     precursors are identified, and no accepted acetylated row is on any other peptide.
echo "=== smoke: protein N-terminal acetylation"
nt="$work/nterm"
mkdir -p "$nt"
"$PY" - "$cfg" "$nt/cfg.json" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1]))
pf = c.setdefault("peptidoforms", {})
pf["variable_mods"] = [
    {"residue": "M", "name": "Oxidation"},
    {"residue": "*", "name": "Acetyl", "position": "protein_n_term"},
]
pf["max_variable_mods"] = 2
json.dump(c, open(sys.argv[2], "w"), indent=2)
PYEOF
"$BIN" digest --fasta test_data/fixture_nterm.fasta --out "$nt/peptides.parquet" \
    --config "$nt/cfg.json"
"$BIN" peptidoforms --peptides "$nt/peptides.parquet" --out "$nt/peptidoforms.parquet" \
    --config "$nt/cfg.json"
"$BIN" predict-frag --peptidoforms "$nt/peptidoforms.parquet" \
    --out-precursors "$nt/lib_prec.parquet" --out-fragments "$nt/lib_frag.parquet" \
    --work-dir "$nt/sidecar" --config "$nt/cfg.json"
"$PY" ci/make_fixture_mzml.py \
    --precursors "$nt/lib_prec.parquet" --fragments "$nt/lib_frag.parquet" \
    --out "$nt/fixture.mzML" --manifest "$nt/planted.json" \
    --n-planted 60 --windows 8 --include-prefix "[Acetyl]-" --quiet
"$BIN" run --fasta test_data/fixture_nterm.fasta --mzml "$nt/fixture.mzML" \
    --out-dir "$nt/out" --config "$nt/cfg.json" --threads 2 > "$nt/run.log" 2>&1 \
    || { tail -30 "$nt/run.log"; exit 1; }
"$PY" - "$nt" "$work/out" test_data/fixture_nterm.fasta <<'PYEOF'
import json, os, re, sys
import pyarrow.parquet as pq

nt, main_out, fasta = sys.argv[1:4]
proteins, seq = [], []
for line in open(fasta):
    if line.startswith(">"):
        if seq:
            proteins.append("".join(seq))
        seq = []
    else:
        seq.append(line.strip())
proteins.append("".join(seq))

def starts_a_protein(pep):
    """Independent of the engine: the first residues of a protein, with or without M."""
    return any(p.startswith(pep) or (p.startswith("M") and p[1:].startswith(pep))
               for p in proteins)

def residues(pf):
    pf = pf[len("DECOY_"):] if pf.startswith("DECOY_") else pf
    return re.sub(r"-?\[[^\]]*\]-?", "", pf)

# Peptides v2 in this arm, v1 in the plain run.
rep = json.load(open(os.path.join(nt, "peptides.parquet.report.json")))
assert rep["schema_version"] == 2, rep["schema_version"]
plain = json.load(open(os.path.join(main_out, "peptides.parquet.report.json")))
assert plain["schema_version"] == 1, plain["schema_version"]
assert "protein_n_term" not in pq.read_schema(os.path.join(main_out, "peptides.parquet")).names
pep = pq.read_table(os.path.join(nt, "peptides.parquet")).to_pydict()
flag = {p: f for p, f, l in zip(pep["peptide"], pep["protein_n_term"], pep["label"]) if l == "target"}
assert flag["GLTDEWQYNSAPVEK"], "a peptide internal in one protein and first in another"
for p, f in flag.items():
    assert f == starts_a_protein(p), (p, f)

# The library: acetylated forms on protein N-terminal targets only, as many decoys.
lib = pq.read_table(os.path.join(nt, "lib_prec.parquet")).to_pydict()
ac = {l: [pf for pf, ll in zip(lib["peptidoform"], lib["label"]) if ll == l and "[Acetyl]-" in pf]
      for l in ("target", "decoy")}
assert ac["target"] and len(ac["target"]) == len(ac["decoy"]), {k: len(v) for k, v in ac.items()}
bad = [pf for pf in ac["target"] if not starts_a_protein(residues(pf))]
assert not bad, bad
assert any(residues(pf) == "GLTDEWQYNSAPVEK" for pf in ac["target"])

# The search: planted acetylated precursors found, none accepted elsewhere.
planted = {p["peptidoform"] for p in json.load(open(os.path.join(nt, "planted.json")))["planted"]
           if p["peptidoform"].startswith("[Acetyl]-")}
s = pq.read_table(os.path.join(nt, "out", "psms_scored.parquet"),
                  columns=["peptidoform", "label", "q_value"]).to_pydict()
accepted = {pf for pf, l, q in zip(s["peptidoform"], s["label"], s["q_value"])
            if l == "target" and q <= 0.01}
found = planted & accepted
print(f"N-terminal acetyl: {len(ac['target'])} target and {len(ac['decoy'])} decoy library "
      f"forms; {len(found)}/{len(planted)} planted acetylated precursors identified")
assert len(planted) >= 10, len(planted)
assert len(found) >= 0.8 * len(planted), (len(found), len(planted))
wrong = [pf for pf in accepted if pf.startswith("[Acetyl]-") and not starts_a_protein(residues(pf))]
assert not wrong, wrong
PYEOF
# The same configuration through `build-library` (the shared FASTA build of `run`,
# `run-experiment` and `build-library`): peptides v2 with the flag, the acetylated forms,
# and the library `run --fasta` built above, byte for byte.
"$BIN" build-library --fasta test_data/fixture_nterm.fasta --out-dir "$nt/buildlib"     --config "$nt/cfg.json" --threads 2 > "$nt/buildlib.log" 2>&1     || { tail -20 "$nt/buildlib.log"; echo "build-library with a protein N-terminal rule failed"; exit 1; }
for f in fragment_library_precursors.parquet fragment_library_fragments.parquet; do
    cmp -s "$nt/out/$f" "$nt/buildlib/$f"         || { echo "build-library built a different $f than run --fasta (protein N-terminal rule)"; exit 1; }
done
"$PY" - "$nt/buildlib" <<'PYEOF'
import json, os, sys
import pyarrow.parquet as pq
d = sys.argv[1]
rep = json.load(open(os.path.join(d, "peptides.parquet.report.json")))
assert rep["schema_version"] == 2, rep["schema_version"]
assert "protein_n_term" in pq.read_schema(os.path.join(d, "peptides.parquet")).names
man = json.load(open(os.path.join(d, "manifest.json")))
assert man["artifacts"]["peptides"]["schema_version"] == 2, man["artifacts"]["peptides"]
lib = pq.read_table(os.path.join(d, "fragment_library_precursors.parquet"),
                    columns=["peptidoform"]).column("peptidoform").to_pylist()
assert any(pf.startswith("[Acetyl]-") for pf in lib), "no acetylated form in the library"
PYEOF
echo "    ok: protein N-terminal acetylation through digest, run and build-library"

# 4a. `predict_frag.library_cache`: the first FASTA run builds the library and stores it,
#     the second finds it and skips digest, peptidoforms and predict-frag. Both must give
#     the plain run's TSVs byte for byte, and a plain FASTA run names the --lib-* reuse.
#     The two runs use the default setting (`"auto"`) under a root of their own; a third
#     names a directory in the configuration, which works whatever MUMDIA_CACHE_DIR says.
echo "=== smoke: FASTA library reused through predict_frag.library_cache"
grep -q "to search another file against this library without building it again" "$work/run2.log" \
    || { echo "a FASTA run did not print the --lib-* reuse hint"; exit 1; }
"$PY" - "$cfg" "$work/libcache.json" "$work/libcache" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1]))
c.setdefault("predict_frag", {})["library_cache"] = sys.argv[3]
json.dump(c, open(sys.argv[2], "w"), indent=2)
PYEOF
# The hit runs under a bound of about one byte: the entry it just used is kept (an entry
# used within the hour is never evicted) and the run says the cache is over the bound.
for arm in cache_store cache_hit cache_explicit; do
    case "$arm" in
        cache_store) env_set=(MUMDIA_CACHE_DIR="$work/cache_root"); arm_cfg="$cfg" ;;
        cache_hit) env_set=(MUMDIA_CACHE_DIR="$work/cache_root" MUMDIA_CACHE_MAX_GB=1e-9); arm_cfg="$cfg" ;;
        cache_explicit) env_set=(MUMDIA_CACHE_DIR=off); arm_cfg="$work/libcache.json" ;;
    esac
    env "${env_set[@]}" "$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" \
        --out-dir "$work/out_$arm" --config "$arm_cfg" --threads 2 \
        > "$work/$arm.log" 2>&1 || { tail -20 "$work/$arm.log"; echo "library-cache arm $arm failed"; exit 1; }
    for f in peptides.tsv precursors.tsv proteins.tsv; do
        cmp -s "$work/out/$f" "$work/out_$arm/$f" \
            || { echo "library-cache arm $arm changed $f"; exit 1; }
    done
done
grep -q "library cache: stored this library" "$work/cache_store.log" \
    || { echo "the first cached run did not store its library"; exit 1; }
grep -q "library cache: reusing the stored library" "$work/cache_hit.log" \
    || { echo "the second cached run did not reuse the stored library"; exit 1; }
[ ! -e "$work/out_cache_hit/peptides.parquet" ] \
    || { echo "the cache hit ran the digest anyway"; exit 1; }
ls "$work"/cache_root/libraries/*/entry.json > /dev/null 2>&1 \
    || { echo "the default library cache is not under MUMDIA_CACHE_DIR/libraries"; exit 1; }
ls "$work"/cache_root/libraries/*/last_used > /dev/null 2>&1 \
    || { echo "the stored library records no last use"; exit 1; }
grep -q "cache: above MUMDIA_CACHE_MAX_GB" "$work/cache_hit.log" \
    || { echo "a cache over MUMDIA_CACHE_MAX_GB was not reported"; exit 1; }
grep -q "library cache: stored this library" "$work/cache_explicit.log" \
    || { echo "a library_cache directory named in the configuration was not used"; exit 1; }
ls "$work"/libcache/*/entry.json > /dev/null 2>&1 \
    || { echo "the named library cache directory holds no entry"; exit 1; }
MUMDIA_CACHE_DIR="$work/cache_root" "$BIN" doctor --config "$cfg" > "$work/doctor_cache.log" 2>&1
grep -q "predict_frag.library_cache: .*libraries (auto), 1 entries" "$work/doctor_cache.log" \
    || { cat "$work/doctor_cache.log"; echo "doctor did not report the default library cache"; exit 1; }
# `mumdia cache clear` (what the desktop's Search caches row calls) removes the entry.
MUMDIA_CACHE_DIR="$work/cache_root" "$BIN" cache clear --json > "$work/cache_clear.json" \
    || { cat "$work/cache_clear.json"; echo "mumdia cache clear failed"; exit 1; }
"$PY" - "$work/cache_clear.json" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1]))
if r["removed"]["entries"] != 1 or r["failed"]:
    sys.exit("mumdia cache clear: %r" % r)
PYEOF
if ls "$work"/cache_root/libraries/*/entry.json > /dev/null 2>&1; then
    echo "mumdia cache clear left a library entry"; exit 1
fi
echo "    ok: stored under MUMDIA_CACHE_DIR/libraries, reused (digest skipped), kept over a bound while in use, a named directory used, all byte-identical to the plain run"

# 4s. Where MuMDIA writes (`mumdia::storage`, docs/14 "Where MuMDIA writes"). A cache root
#     that cannot be written switches the default caches off with one warning, and the run
#     is byte-identical to the plain one, which ran with MUMDIA_CACHE_DIR=off; `--temp-dir`
#     moves the temporary files of the engine and its workers without changing a byte; an
#     output directory that cannot be written stops the run before any stage, naming the
#     fix; `doctor --json` reports every location.
echo "=== smoke: storage locations"
ro="$work/ro_cache"
mkdir -p "$ro"
chmod 555 "$ro"
if ( : > "$ro/.probe" ) 2> /dev/null; then
    rm -f "$ro/.probe"
    echo "    skip: a read-only directory is writable here (root, or no POSIX permissions)"
else
    MUMDIA_CACHE_DIR="$ro" "$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" \
        --out-dir "$work/out_ro_cache" --config "$cfg" --threads 2 \
        > "$work/ro_cache.log" 2>&1 || { tail -20 "$work/ro_cache.log"; echo "a read-only cache root failed the run"; exit 1; }
    grep -q "cache root from MUMDIA_CACHE_DIR is not writable" "$work/ro_cache.log" \
        || { tail -20 "$work/ro_cache.log"; echo "a read-only cache root was not reported"; exit 1; }
    for f in peptides.tsv precursors.tsv proteins.tsv; do
        cmp -s "$work/out/$f" "$work/out_ro_cache/$f" \
            || { echo "a read-only cache root changed $f"; exit 1; }
    done
    [ -z "$(ls -A "$ro")" ] || { echo "the read-only cache root was written to"; exit 1; }
fi
chmod 755 "$ro"
"$BIN" --temp-dir "$work/temp_arm" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" \
    --out-dir "$work/out_temp_dir" --config "$cfg" --threads 2 \
    > "$work/temp_dir.log" 2>&1 || { tail -20 "$work/temp_dir.log"; echo "--temp-dir failed the run"; exit 1; }
[ -d "$work/temp_arm" ] || { echo "--temp-dir did not create its directory"; exit 1; }
for f in peptides.tsv precursors.tsv proteins.tsv; do
    cmp -s "$work/out/$f" "$work/out_temp_dir/$f" \
        || { echo "--temp-dir changed $f"; exit 1; }
done
# Below a file, so no directory can be created there. A path relative to the repository
# root, which the engine and this shell both resolve the same way; on the Windows runner a
# `/tmp/...` argument reaches the engine unconverted and names another directory.
if "$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" \
    --out-dir test_data/fixture.fasta/out --config "$cfg" --threads 2 > "$work/blocked.log" 2>&1; then
    tail -5 "$work/blocked.log"
    echo "a run into an unwritable output directory did not fail"; exit 1
fi
grep -q "the output directory is not writable" "$work/blocked.log" \
    || { tail -5 "$work/blocked.log"; echo "an unwritable output directory was not named"; exit 1; }
if "$BIN" build-library --fasta test_data/fixture.fasta --out-dir test_data/fixture.fasta/lib \
    --config "$cfg" --threads 2 > "$work/blocked_lib.log" 2>&1; then
    tail -5 "$work/blocked_lib.log"
    echo "build-library into an unwritable output directory did not fail"; exit 1
fi
grep -q "the output directory is not writable" "$work/blocked_lib.log" \
    || { tail -5 "$work/blocked_lib.log"; echo "build-library did not name an unwritable output directory"; exit 1; }
# The engine defaults name the native predictors, which a FASTA search refuses before the
# digest unless `predict_frag.allow_native_predictors` is set (the smoke configuration sets
# it). Without --config, `run` and `build-library` must stop with the reason and write nothing.
echo "=== smoke: a FASTA search on the native predictors is refused without the opt-in"
for cmd in run build-library; do
    if [ "$cmd" = run ]; then
        refused_args=(run --mzml "$work/fixture.mzML")
    else
        refused_args=(build-library)
    fi
    if "$BIN" "${refused_args[@]}" --fasta test_data/fixture.fasta \
        --out-dir "$work/out_refused_$cmd" --threads 2 > "$work/refused_$cmd.log" 2>&1; then
        tail -5 "$work/refused_$cmd.log"
        echo "$cmd on the native predictors without the opt-in did not fail"; exit 1
    fi
    grep -q "$cmd: refusing to build the library of this FASTA search" "$work/refused_$cmd.log" \
        && grep -q "predict_frag.allow_native_predictors = true" "$work/refused_$cmd.log" \
        || { tail -5 "$work/refused_$cmd.log"; echo "$cmd did not name the native refusal"; exit 1; }
    [ ! -e "$work/out_refused_$cmd" ] \
        || { echo "a refused $cmd wrote its output directory"; exit 1; }
done
"$BIN" doctor --config "$cfg" --json --no-import-check --out-dir "$work/out" > "$work/doctor_storage.json"
"$PY" - "$work/doctor_storage.json" <<'PYEOF'
import json, sys
s = json.load(open(sys.argv[1]))["storage"]
roles = {l["role"]: l for l in s["locations"]}
assert s["ok"], s
for r in ("output", "sidecar", "temp", "cache_root", "models"):
    assert r in roles, (r, sorted(roles))
assert roles["output"]["status"] in ("ok", "warn") and roles["output"]["dir"]["writable"], roles["output"]
PYEOF
echo "    ok: a read-only cache root and --temp-dir leave the output byte-identical, an unwritable output directory stops run and build-library, doctor reports the locations"

# 4a'. `build-library` (issue #233): the plain run's library, built without spectra. It must
#      be the library `run --fasta` builds, byte for byte, and be stored under the key that
#      run computes, so a FASTA run after it finds the library and skips the build. The
#      same build with --ion-mobility on is the same library when nothing predicts 1/K0, and
#      a prefilter before prediction, whose library depends on spectra, is refused.
echo "=== smoke: build-library, then a FASTA run that finds the library"
bl_env=(MUMDIA_CACHE_DIR="$work/buildlib_root")
env "${bl_env[@]}" "$BIN" build-library --fasta test_data/fixture.fasta \
    --out-dir "$work/out_buildlib" --config "$cfg" --threads 2 > "$work/buildlib.log" 2>&1 \
    || { tail -20 "$work/buildlib.log"; echo "build-library failed"; exit 1; }
for f in fragment_library_precursors.parquet fragment_library_fragments.parquet; do
    cmp -s "$work/out/$f" "$work/out_buildlib/$f" \
        || { echo "build-library built a different $f than run --fasta"; exit 1; }
done
env "${bl_env[@]}" "$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" \
    --out-dir "$work/out_after_buildlib" --config "$cfg" --threads 2 \
    > "$work/after_buildlib.log" 2>&1 \
    || { tail -20 "$work/after_buildlib.log"; echo "the run after build-library failed"; exit 1; }
grep -q "library cache: reusing the stored library" "$work/after_buildlib.log" \
    || { echo "a FASTA run after build-library did not find the library it built"; exit 1; }
for f in peptides.tsv precursors.tsv proteins.tsv; do
    cmp -s "$work/out/$f" "$work/out_after_buildlib/$f" \
        || { echo "the run on the build-library library changed $f"; exit 1; }
done
env "${bl_env[@]}" "$BIN" build-library --fasta test_data/fixture.fasta \
    --out-dir "$work/out_buildlib_im" --config "$cfg" --ion-mobility on \
    > "$work/buildlib_im.log" 2>&1 \
    || { tail -20 "$work/buildlib_im.log"; echo "build-library --ion-mobility on failed"; exit 1; }
"$PY" - "$work/out_buildlib/library.json" "$work/out_buildlib_im/library.json" \
    "$work/out_buildlib/manifest.json" <<'PYEOF'
import json, sys
built, im, man = (json.load(open(p)) for p in sys.argv[1:4])
assert built["origin"] == "built" and built["cache"]["stored"], built
assert built["precursors"]["rows"] > 0 and built["fragments"]["rows"] > 0, built
assert built["precursors"]["targets"] + built["precursors"]["decoys"] == built["precursors"]["rows"]
assert built["reuse"]["library_irt"] in ("library", "deeplc"), built["reuse"]
assert "--lib-precursors" in built["reuse"]["library"], built["reuse"]
assert im["origin"] == "library-cache" and im["cache"]["key"] == built["cache"]["key"], im
assert man["artifacts"]["fragment_library_precursors"]["producing_stage"] == "predict-frag", man
PYEOF
if env "${bl_env[@]}" "$BIN" build-library --fasta test_data/fixture.fasta \
    --out-dir "$work/out_buildlib_prescreen" --config "$work/prescreen.json" \
    > "$work/buildlib_prescreen.log" 2>&1; then
    echo "build-library built a library with a prefilter before prediction"; exit 1
fi
grep -q "prescreen.tag_prefilter filters the peptidoforms on a run's spectra" \
    "$work/buildlib_prescreen.log" \
    || { tail -5 "$work/buildlib_prescreen.log"; echo "the prefilter refusal does not name it"; exit 1; }
echo "    ok: build-library wrote the run's library byte for byte, a FASTA run found it, --ion-mobility on kept the key, a prefilter was refused"

# 4m. Precursor m/z limits (`peptidoforms.precursor_mz_min` / `precursor_mz_max`, #276), set
#     to the middle half of the fixture's isolation-window span. Every library precursor
#     lies inside, targets and decoys stay equal in number, the library keeps its
#     contiguous candidate ids and ascending m/z, the run warns that its windows extend
#     past the range and completes, and the identifications inside the range are those of
#     the unlimited run (by (peptidoform, charge) on precursors.tsv).
echo "=== smoke: precursor m/z limits"
mzl="$work/mzlimits"
mkdir -p "$mzl"
"$PY" - "$cfg" "$work/out/spectra/isolation_windows.parquet" "$mzl/cfg.json" "$mzl/range.json" <<'PYEOF'
import json, sys
import pyarrow.parquet as pq
c = json.load(open(sys.argv[1]))
w = pq.read_table(sys.argv[2]).to_pydict()
lo, hi = min(w["lower"]), max(w["upper"])
span = hi - lo
rlo, rhi = round(lo + span / 4, 3), round(hi - span / 4, 3)
c.setdefault("peptidoforms", {}).update({"precursor_mz_min": rlo, "precursor_mz_max": rhi})
json.dump(c, open(sys.argv[3], "w"), indent=2)
json.dump({"min": rlo, "max": rhi, "windows": [lo, hi]}, open(sys.argv[4], "w"))
print(f"precursor m/z limits {rlo}-{rhi} inside the windows {lo:.2f}-{hi:.2f}")
PYEOF
"$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" \
    --out-dir "$mzl/out" --config "$mzl/cfg.json" --threads 2 > "$mzl/run.log" 2>&1 \
    || { tail -20 "$mzl/run.log"; echo "the run with precursor m/z limits failed"; exit 1; }
grep -q "does not cover this run's isolation" "$mzl/run.log" \
    || { echo "the run did not warn that its windows extend past the precursor m/z range"; exit 1; }
"$PY" - "$mzl/range.json" "$mzl/out" "$work/out" <<'PYEOF'
import csv, json, os, sys
import pyarrow.parquet as pq
r = json.load(open(sys.argv[1]))
lo, hi, out, ref = r["min"], r["max"], sys.argv[2], sys.argv[3]
tol = 1e-6
lib = pq.read_table(os.path.join(out, "fragment_library_precursors.parquet")).to_pydict()
full = pq.read_table(os.path.join(ref, "fragment_library_precursors.parquet")).to_pydict()
mz = lib["precursor_mz"]
assert mz and all(lo - tol <= m <= hi + tol for m in mz), (lo, hi, min(mz), max(mz))
assert lib["candidate_id"] == list(range(len(mz))), "candidate_id is not 0..n"
assert all(a <= b for a, b in zip(mz, mz[1:])), "precursor_mz is not ascending"
labels = lib["label"]
assert labels.count("target") == labels.count("decoy") > 0, (labels.count("target"), labels.count("decoy"))
# Exactly the unlimited library's precursors inside the range, no more and no fewer.
key = lambda t, i: (t["peptidoform"][i], t["charge"][i], t["label"][i])
want = {key(full, i) for i, m in enumerate(full["precursor_mz"]) if lo - tol <= m <= hi + tol}
got = {key(lib, i) for i in range(len(mz))}
assert got == want, (len(got), len(want), sorted(want - got)[:5], sorted(got - want)[:5])
assert len(got) < len(full["precursor_mz"]), "the limits removed nothing"
rep = json.load(open(os.path.join(out, "peptidoforms.parquet.report.json")))
assert rep["stats"]["out_of_mz_range_rows"] > 0, rep["stats"]
assert rep["params"]["precursor_mz_min"] == lo, rep["params"]
def ids(d):
    rows = csv.DictReader(open(os.path.join(d, "precursors.tsv")), delimiter="\t")
    return {(x["precursor"], x["charge"]) for x in rows
            if lo - tol <= float(x["precursor_mz"]) <= hi + tol}
inside, limited = ids(ref), ids(out)
n = len(inside & limited)
print(f"precursor m/z limits: library {len(got)} of {len(full['precursor_mz'])} precursors; "
      f"{n} of the {len(inside)} precursors the unlimited run accepts inside the range, "
      f"{len(limited)} accepted with the limits")
assert inside and n >= 0.9 * len(inside), (n, len(inside))
PYEOF
echo "    ok: precursor m/z limits kept exactly the in-range precursors, in pairs, and their identifications"

# 4b. A malformed retention time must not abort the run.
#
#     Regression test for a reproduced crash: one `NaN` scan start time in one scan of
#     an mzML passed `convert` unchecked, was written into the spectra artifact, and
#     aborted `mumdia run` inside extract with `called `Option::unwrap()` on a `None`
#     value`, naming neither the file, nor the scan, nor the value. The peak filter had
#     this hole closed for m/z and intensity; retention time was missed, and it is the
#     value every later stage keys on.
#
#     Asserts the three things that matter: the run completes, convert says what it
#     dropped, and the result is the same as from the clean file (the poisoned scan is
#     one of 480, and dropping it must not change which peptides are found).
echo "=== smoke: a NaN retention time must be dropped, not fatal"
"$PY" - "$work/fixture.mzML" "$work/fixture_nan_rt.mzML" <<'PYEOF'
import io, sys
src, dst = sys.argv[1], sys.argv[2]
s = io.open(src, encoding="utf-8").read()
marker = 'scan start time" value="0.003704"'
if marker not in s:
    sys.exit(f"fixture no longer contains {marker!r}; update this check")
io.open(dst, "w", encoding="utf-8", newline="").write(
    s.replace(marker, 'scan start time" value="NaN"', 1))
PYEOF
"$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture_nan_rt.mzML" \
    --out-dir "$work/out_nan_rt" --config "$cfg" --threads 2 \
    > "$work/run_nan_rt.log" 2>&1 \
    || { echo "a single NaN retention time aborted the run"; tail -20 "$work/run_nan_rt.log"; exit 1; }
grep -q "nonfinite_rt=1" "$work/run_nan_rt.log" \
    || { echo "convert did not report the dropped spectrum"; exit 1; }
diff <(cut -f1-3 "$work/out/peptides.tsv") <(cut -f1-3 "$work/out_nan_rt/peptides.tsv") \
    > /dev/null \
    || { echo "dropping one unusable scan changed the identifications"; exit 1; }
echo "    ok: run completed, drop reported, identifications unchanged"

# 4c. The GROUPED orchestrator (`groups.window_groups > 1`), which nothing covered.
#
#     `run_groups` is a second orchestrator: it cuts the library into m/z bands, seeds,
#     calibrates, extracts, features and competes each band separately, and pools the
#     results back into the artifacts the ungrouped path writes. Every test in the Rust
#     suite and every arm above runs the UNGROUPED path, so a wiring regression in
#     run_groups -- a band lent the wrong buffer, a stale buffer, a band pooled out of
#     order -- passed the whole suite. It is checked here rather than as a Rust
#     integration test because the tiny hand-crafted fixture in `tests/pipeline.rs` cannot
#     drive it: run_groups needs converted spectra with several isolation windows, a
#     library with row-group statistics on `precursor_mz`, and a retention-time model
#     fitted on confident seed anchors, all of which this fixture already has and that one
#     would have to fake.
#
#     `calibration: global` (the only value since 0.15.0): the bands calibrate on the pooled
#     seed, which at the default `q_train` has anchors on this fixture. The refusal of a
#     pooled seed without anchors is checked right after this arm.
echo "=== smoke: the grouped orchestrator"
cat > "$work/grouped.json" <<'JSONEOF'
{
  "predict_frag": { "allow_native_predictors": true },
  "features": { "set": "extended" },
  "extract": { "apex_count_window": 5, "apex_rt_prior_s": 120.0, "gate_min_score": 0.2 },
  "groups": { "window_groups": 3, "parallel": 2, "calibration": "global" }
}
JSONEOF
"$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" \
    --out-dir "$work/out_grouped" --config "$work/grouped.json" --threads 4 \
    > "$work/grouped.log" 2>&1 \
    || { tail -30 "$work/grouped.log"; echo "the grouped run failed"; exit 1; }
"$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" \
    --out-dir "$work/out_grouped2" --config "$work/grouped.json" --threads 4 \
    > "$work/grouped2.log" 2>&1 \
    || { tail -30 "$work/grouped2.log"; echo "the second grouped run failed"; exit 1; }

# Three bands were planned, and each writes its own competed table.
grep -q '"window_groups": 3' "$work/out_grouped/groups/plan.json" \
    || { echo "the grouped run did not plan three bands"; exit 1; }
for g in g00 g01 g02; do
    test -s "$work/out_grouped/groups/$g/psms_competed.parquet" \
        || { echo "band $g produced no competed table"; exit 1; }
done

# The run's spectra are decoded ONCE PER PHASE, not once per band. Before the buffers were
# shared each band's search-seed and each band's extract opened the artifact itself, which
# on three bands was six MS2 decodes and three MS1 decodes; the counts below are what
# regresses if a band is ever handed its own copy again.
# No `$` anchor: the engine's log lines end CRLF on a Windows runner, so an
# end-of-line anchor after the stage name matches nothing there. Both names are
# unique substrings in the log as it is.
n_ms2=$(grep -c 'stage=load-ms2' "$work/grouped.log" || true)
n_ms1=$(grep -c 'stage=load-ms1' "$work/grouped.log" || true)
[ "$n_ms2" = "2" ] || { echo "expected 2 MS2 decodes for 3 bands, saw $n_ms2"; exit 1; }
[ "$n_ms1" = "1" ] || { echo "expected 1 MS1 decode for 3 bands, saw $n_ms1"; exit 1; }

# The grouped path identifies peptides, and does so reproducibly. Not compared against the
# ungrouped run: banding changes the competition population and the pooled q denominator,
# so the two are not expected to agree row for row (measured on this fixture: 150 rows
# ungrouped).
n_grouped=$(($(wc -l < "$work/out_grouped/peptides.tsv") - 1))
[ "$n_grouped" -ge 100 ] \
    || { echo "the grouped run found only $n_grouped peptides; expected at least 100"; exit 1; }
diff "$work/out_grouped/peptides.tsv" "$work/out_grouped2/peptides.tsv" > /dev/null \
    || { echo "two grouped runs of the same input disagree"; exit 1; }
# No DeepLC step ran on the bands, so the manifest names the FASTA library's own RT model.
grep -q '"rt_predictor": "Native"' "$work/out_grouped/manifest.json" \
    || { grep rt_predictor "$work/out_grouped/manifest.json"; echo "the grouped run's manifest names the wrong RT model"; exit 1; }
echo "    ok: 3 bands, $n_ms2 MS2 + $n_ms1 MS1 decodes, $n_grouped peptides, reproducible"

#     Without `groups.allow_unbounded_rt` a grouped run stops before a band extracts with
#     unbounded RT windows (docs/33 section 4c). The seeds are counted right after
#     `seed-pool`, so the refusal comes before any band slice, DeepLC sidecar or retention-
#     time fit, and before the spectra are decoded for extraction: the MS2 is decoded once
#     (the seeding phase) instead of twice. A `q_train` below the pooled seed's `1/T` floor
#     leaves the pooled seed without anchors; the same search with the key set must
#     extract, with the warning, which is the allowed branch.
echo "=== smoke: a grouped run refuses unbounded RT windows"
cat > "$work/grouped_refused_global.json" <<'JSONEOF'
{
  "predict_frag": { "allow_native_predictors": true },
  "features": { "set": "extended" },
  "extract": { "apex_count_window": 5, "apex_rt_prior_s": 120.0, "gate_min_score": 0.2 },
  "rt_im_train": { "q_train": 0.001 },
  "groups": { "window_groups": 2, "calibration": "global" }
}
JSONEOF
for arm in grouped_refused_global; do
    if "$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" \
        --out-dir "$work/out_$arm" --config "$work/$arm.json" --threads 4 \
        > "$work/$arm.log" 2>&1; then
        echo "$arm: a grouped run without anchors extracted with unbounded windows"; exit 1
    fi
    grep -q 'groups.allow_unbounded_rt = true' "$work/$arm.log" \
        || { tail -5 "$work/$arm.log"; echo "$arm: the refusal does not name the key"; exit 1; }
    grep -q "would be unbounded in .*out_$arm" "$work/$arm.log" \
        || { echo "$arm: the refusal does not name the run's directory"; exit 1; }
    for f in "$work/out_$arm"/groups/g*/run_windows.parquet \
             "$work/out_$arm"/groups/g*/cal.json \
             "$work/out_$arm"/groups/g*/psms_extracted.parquet; do
        if [ -e "$f" ]; then echo "$arm: a refused band wrote $f"; exit 1; fi
    done
    n_ms2=$(grep -c 'stage=load-ms2' "$work/$arm.log" || true)
    [ "$n_ms2" = "1" ] \
        || { echo "$arm: the refusal came after the extraction decode ($n_ms2 MS2 decodes)"; exit 1; }
    if grep -q 'stage=rt-' "$work/$arm.log"; then
        echo "$arm: the refusal came after a retention-time stage started"; exit 1
    fi
done
grep -q 'groups: the retention-time windows would be unbounded' \
    "$work/grouped_refused_global.log" \
    || { echo "the global refusal is not the pooled one"; exit 1; }
grep -q 'The pooled seed of the 2 bands has 0 target anchors' "$work/grouped_refused_global.log" \
    || { echo "the global refusal does not count the pooled seed's anchors"; exit 1; }
grep -q 'the learned fragment tolerance of' "$work/grouped_refused_global.log" \
    || { echo "the global refusal does not give the learned fragment tolerance"; exit 1; }
sed 's/"calibration": "global" }/"calibration": "global", "allow_unbounded_rt": true }/' \
    "$work/grouped_refused_global.json" > "$work/grouped_allowed_global.json"
grep -q '"allow_unbounded_rt": true' "$work/grouped_allowed_global.json" \
    || { echo "could not derive the allowed global config"; exit 1; }
"$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" \
    --out-dir "$work/out_grouped_allowed_global" --config "$work/grouped_allowed_global.json" \
    --threads 4 > "$work/grouped_allowed_global.log" 2>&1 \
    || { tail -30 "$work/grouped_allowed_global.log"; echo "the allowed global grouped run failed"; exit 1; }
grep -q 'because groups.allow_unbounded_rt = true' "$work/grouped_allowed_global.log" \
    || { echo "the allowed global run extracted with unbounded windows without the warning"; exit 1; }
n_ms2=$(grep -c 'stage=load-ms2' "$work/grouped_allowed_global.log" || true)
[ "$n_ms2" = "2" ] \
    || { echo "the allowed global run did not reach the extraction decode ($n_ms2 MS2 decodes)"; exit 1; }
echo "    ok: a run without anchors stops after the seed; allowed, it extracts"

# The default grouped run above left the competed rows and the chromatograms per band
# (`groups.pool_competed` and `groups.pool_chromatograms` are `false` by default since
# 2026-09-26): rescore read the three band tables with a table-to-source map and quant read
# the three band chromatogram tables with the overlap losers. The same run with both pooled
# tables written must give the same scored table and the same quant tables byte for byte.
# The fixture's bands do not overlap, so the competed option applies; the log lines and the
# absent and present pooled tables prove which path each run took.
echo "=== smoke: the grouped run's band tables against the pooled run-level tables"
grep -q 'the competed rows stay per band' "$work/grouped.log" \
    || { echo "the default grouped run did not leave the competed rows per band"; exit 1; }
test ! -e "$work/out_grouped/psms_competed.parquet" \
    || { echo "the default grouped run wrote a pooled psms_competed.parquet"; exit 1; }
grep -q 'the chromatograms stay per band' "$work/grouped.log" \
    || { echo "the default grouped run did not leave the chromatograms per band"; exit 1; }
test ! -e "$work/out_grouped/chromatograms.parquet" \
    || { echo "the default grouped run wrote a pooled chromatograms.parquet"; exit 1; }
test -s "$work/out_grouped/groups/overlap_losers.parquet" \
    || { echo "the default grouped run did not persist the overlap losers"; exit 1; }
sed 's/"calibration": "global" }/"calibration": "global", "pool_competed": true, "pool_chromatograms": true }/' \
    "$work/grouped.json" > "$work/grouped_pool.json"
grep -q '"pool_competed": true' "$work/grouped_pool.json" \
    || { echo "could not derive the pool_competed = true config"; exit 1; }
grep -q '"pool_chromatograms": true' "$work/grouped_pool.json" \
    || { echo "could not derive the pool_chromatograms = true config"; exit 1; }
"$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" \
    --out-dir "$work/out_grouped_pool" --config "$work/grouped_pool.json" --threads 4 \
    > "$work/grouped_pool.log" 2>&1 \
    || { tail -30 "$work/grouped_pool.log"; echo "the grouped run with the pooled tables failed"; exit 1; }
if grep -q 'stay per band' "$work/grouped_pool.log"; then
    echo "groups.pool_competed / pool_chromatograms = true left a table per band"; exit 1
fi
test -s "$work/out_grouped_pool/psms_competed.parquet" \
    || { echo "groups.pool_competed = true wrote no pooled psms_competed.parquet"; exit 1; }
test -s "$work/out_grouped_pool/chromatograms.parquet" \
    || { echo "groups.pool_chromatograms = true wrote no pooled chromatograms.parquet"; exit 1; }
test ! -e "$work/out_grouped_pool/groups/overlap_losers.parquet" \
    || { echo "the overlap losers were written beside the pooled chromatograms"; exit 1; }
cmp -s "$work/out_grouped/psms_scored.parquet" "$work/out_grouped_pool/psms_scored.parquet" \
    || { echo "rescoring the pooled competed table changed psms_scored.parquet"; exit 1; }
for f in peptide_quant.parquet protein_group_quant.parquet fragment_quant.parquet peptides.tsv precursors.tsv proteins.tsv; do
    cmp -s "$work/out_grouped/$f" "$work/out_grouped_pool/$f" \
        || { echo "quantifying the pooled chromatograms changed $f"; exit 1; }
done
echo "    ok: band tables rescored and quantified; psms_scored and the quant tables byte-identical to the pooled run's"

# 4d. Two bands under the default `calibration: global`: the pooled fragment mass
#     calibration is the one the ungrouped run fitted (docs/33 section 4a). Until
#     2026-09-25 each band offered only its 2,000 best targets as calibrants, which was
#     short at 2 and 4 bands on real data; every target is offered now. The fixture's
#     bands hold fewer than 2,000 targets, so this pins the equality on real spectra and
#     the test `a_two_band_pooled_mass_calibration_equals_the_unbanded_fit`
#     (`tests/pipeline.rs`) pins the case the prefix got wrong.
echo "=== smoke: two bands, global calibration, pooled mass calibration"
cat > "$work/grouped_2b.json" <<'JSONEOF'
{
  "predict_frag": { "allow_native_predictors": true },
  "features": { "set": "extended" },
  "extract": { "apex_count_window": 5, "apex_rt_prior_s": 120.0, "gate_min_score": 0.2 },
  "groups": { "window_groups": 2, "calibration": "global" }
}
JSONEOF
"$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" \
    --out-dir "$work/out_grouped_2b" --config "$work/grouped_2b.json" --threads 2 \
    > "$work/grouped_2b.log" 2>&1 \
    || { tail -30 "$work/grouped_2b.log"; echo "the two-band run failed"; exit 1; }
"$PY" - "$work/out/seed_psms.parquet.masscal.json" \
    "$work/out_grouped_2b/seed_psms.parquet.masscal.json" <<'PYEOF'
import json, sys
one = json.load(open(sys.argv[1], encoding="utf-8"))
two = json.load(open(sys.argv[2], encoding="utf-8"))
if two.get("masscal_source") != "pooled_deviations":
    sys.exit("the two-band run did not fit its mass calibration on the pooled deviations: %r"
             % two.get("masscal_source"))
if one["n_dev"] != two["n_dev"]:
    sys.exit("the pooled mass calibration saw %d calibrant deviations, the ungrouped run %d"
             % (two["n_dev"], one["n_dev"]))
for key in ("frag_ppm_offset", "frag_tol_ppm"):
    a, b = float(one[key]), float(two[key])
    # The sidecar stores deviations as f32, so the two agree to f32 precision.
    if abs(a - b) > 1e-5 * max(1.0, abs(a)):
        sys.exit("%s: pooled %r against ungrouped %r" % (key, b, a))
print("    ok: 2 bands, %d calibrant deviations, frag_tol_ppm %.6g, as ungrouped"
      % (two["n_dev"], float(two["frag_tol_ppm"])))
PYEOF

# 4e. The chromatogram v2 layout (`extract.chromatogram_schema = 2`, the default since
#     2026-09-27, docs/15 "Layout v2"): the RT axis once per candidate per row group, each
#     trace trimmed to its nonzero run. Every reader rebuilds the v1 rows from it, so every
#     table after extract of the default run in `$work/out` must be an explicit v1 run's,
#     byte for byte, while the default chromatogram table says schema 2 and stores its lists
#     as `rt_axis`/`intensity_trimmed`, never as `rt`/`intensity`. A second v2 run puts a
#     row-group seam at EVERY row (`MUMDIA_CHROM_ROW_GROUP_ROWS=1`, a test knob that moves
#     only the seams), so no row may take its axis from another row and every read that
#     starts at a seam must still find one; the same bytes again. Then the grouped run of 4c
#     under v1, pooled and per band, against the default grouped run (v2, per band): the pool
#     splices band tables of either layout and quant reads either.
echo "=== smoke: chromatograms v2 leave every downstream table byte-identical"
"$PY" - "$cfg" "$work/chrom_v1.json" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1], encoding="utf-8"))
c.setdefault("extract", {})["chromatogram_schema"] = 1
json.dump(c, open(sys.argv[2], "w", encoding="utf-8"), indent=2)
PYEOF
"$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" \
    --out-dir "$work/out_chrom_v1" --config "$work/chrom_v1.json" --threads 2 \
    > "$work/chrom_v1.log" 2>&1 \
    || { tail -30 "$work/chrom_v1.log"; echo "the chromatograms v1 run failed"; exit 1; }
MUMDIA_CHROM_ROW_GROUP_ROWS=1 "$BIN" run --fasta test_data/fixture.fasta \
    --mzml "$work/fixture.mzML" --out-dir "$work/out_chrom_v2_rg1" \
    --config "$cfg" --threads 2 > "$work/chrom_v2_rg1.log" 2>&1 \
    || { tail -30 "$work/chrom_v2_rg1.log"; echo "the v2 run with a seam at every row failed"; exit 1; }
grep -q 'chromatogram row groups resized' "$work/chrom_v2_rg1.log" \
    || { echo "MUMDIA_CHROM_ROW_GROUP_ROWS did not reach extract"; exit 1; }
for d in out_chrom_v1 out_chrom_v2_rg1; do
    for f in psms_extracted.parquet features.parquet psms_competed.parquet psms_scored.parquet \
             peptide_quant.parquet protein_group_quant.parquet fragment_quant.parquet \
             peptides.tsv precursors.tsv proteins.tsv; do
        cmp -s "$work/out/$f" "$work/$d/$f" \
            || { echo "the chromatogram layout ($d) changed $f"; exit 1; }
    done
done
"$PY" - "$work/grouped.json" "$work/grouped_v1.json" "$work/grouped_nopool_v1.json" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1], encoding="utf-8"))
c.setdefault("extract", {})["chromatogram_schema"] = 1
# Pooled, because the manifest check below reads the pooled `chromatograms` record; the
# per-band arm is the default (`groups.pool_chromatograms = false` since 2026-09-26).
c["groups"]["pool_chromatograms"] = True
json.dump(c, open(sys.argv[2], "w", encoding="utf-8"), indent=2)
c["groups"]["pool_chromatograms"] = False
json.dump(c, open(sys.argv[3], "w", encoding="utf-8"), indent=2)
PYEOF
for arm in grouped_v1 grouped_nopool_v1; do
    "$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" \
        --out-dir "$work/out_$arm" --config "$work/$arm.json" --threads 4 \
        > "$work/$arm.log" 2>&1 \
        || { tail -30 "$work/$arm.log"; echo "the grouped chromatograms v1 run ($arm) failed"; exit 1; }
    for f in psms_scored.parquet peptide_quant.parquet protein_group_quant.parquet \
             fragment_quant.parquet peptides.tsv precursors.tsv proteins.tsv; do
        cmp -s "$work/out_grouped/$f" "$work/out_$arm/$f" \
            || { echo "the chromatogram layout changed $f of the grouped run ($arm)"; exit 1; }
    done
done
"$PY" - "$work" <<'PYEOF'
import json, os, sys
import pyarrow.parquet as pq
work = sys.argv[1]
def rec(d):
    m = json.load(open(os.path.join(work, d, "manifest.json"), encoding="utf-8"))
    return m["artifacts"]["chromatograms"]
def check(ok, what):
    if not ok:
        sys.exit("chromatograms v2: " + what)
v1 = os.path.join(work, "out_chrom_v1", "chromatograms.parquet")
v2 = os.path.join(work, "out", "chromatograms.parquet")
rg1 = os.path.join(work, "out_chrom_v2_rg1", "chromatograms.parquet")
check(rec("out")["schema_version"] == 2, "the default run does not record schema 2")
check(rec("out_chrom_v2_rg1")["schema_version"] == 2,
      "out_chrom_v2_rg1 does not record chromatograms schema 2")
for d in ("out_chrom_v1", "out_grouped_v1"):
    check(rec(d)["schema_version"] == 1, f"{d} does not record chromatograms schema 1")
f1, f2, fr = pq.ParquetFile(v1), pq.ParquetFile(v2), pq.ParquetFile(rg1)
names = lambda f: f.schema_arrow.names
V1_LISTS = {"rt", "intensity"}
V2_COLS = {"rt_axis", "intensity_trimmed", "trace_offset", "trace_len"}
check(V1_LISTS <= set(names(f1)) and not V2_COLS & set(names(f1)),
      "the schema 1 table is not v1: it lacks rt/intensity or has a v2 column")
# The v2 lists are renamed so that a reader that knows only v1 stops at the missing `rt`
# instead of taking an empty axis beside a trimmed trace for an observed row.
for f, d in ((f2, "out"), (fr, "out_chrom_v2_rg1")):
    check(V2_COLS <= set(names(f)) and not V1_LISTS & set(names(f)),
          f"the {d} table does not have the v2 columns in place of rt/intensity")
check(f1.metadata.num_rows == f2.metadata.num_rows == fr.metadata.num_rows,
      "the layouts hold different row counts")
check(all(fr.metadata.row_group(i).num_rows == 1 for i in range(fr.metadata.num_row_groups)),
      "MUMDIA_CHROM_ROW_GROUP_ROWS=1 did not put a seam at every row")
t1 = pq.read_table(v1, columns=["rt", "intensity"])
t2 = pq.read_table(v2, columns=["rt_axis", "intensity_trimmed"])
vals = lambda t, c: sum(len(x) for x in t.column(c).to_pylist())
s1, s2 = os.path.getsize(v1), os.path.getsize(v2)
print("    ok: %d rows; rt values %d -> %d, intensity values %d -> %d; %d -> %d bytes (%.1f%% smaller)"
      % (f1.metadata.num_rows, vals(t1, "rt"), vals(t2, "rt_axis"), vals(t1, "intensity"),
         vals(t2, "intensity_trimmed"), s1, s2, 100.0 * (1 - s2 / s1)))
PYEOF
echo "    ok: every table after extract byte-identical between v1 and the default v2, ungrouped (default seams and a seam at every row) and grouped (pooled and per band)"

# 5. The multi-run orchestrator. Nothing tested it: `run-experiment` has a pooled
#    rescore, a by-source split, per-run quant and a cross-run LFQ that the
#    single-run path never reaches, and a split that drops rows produces plausible
#    numbers rather than an error. Two copies of the same fixture also make the
#    per-run outputs directly comparable: identical input must give identical rows.
echo "=== smoke: run-experiment over two runs"
cp "$work/fixture.mzML" "$work/fixture_b.mzML"
# The sequential reference every scheduler below is compared against. `parallel_runs` and
# `overlap_front_threads` default to "auto" since 2026-09-27, so it is pinned by hand.
"$PY" - "$cfg" "$work/exp_seq.json" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1]))
c.setdefault("experiment", {}).update(parallel_runs=1, overlap_front_threads=0)
json.dump(c, open(sys.argv[2], "w"), indent=2)
PYEOF
# `--retain all`: arm 5a reads `first_pass/`, arm 5r compares every tier against this
# unpruned experiment and prunes a copy of it with the script, and later arms compare whole
# directories with it. The default tier (`evidence`) is run in arms 5b and 5r.
"$BIN" run-experiment --fasta test_data/fixture.fasta \
    --mzml "$work/fixture.mzML" --mzml "$work/fixture_b.mzML" \
    --run-names a --run-names b --retain all \
    --out-dir "$work/exp" --config "$work/exp_seq.json" > "$work/exp.log" 2>&1 \
    || { tail -30 "$work/exp.log"; exit 1; }
# The experiment-wide report once more, at a looser threshold, through the standalone
# command: on this fixture the pooled peptide-level q never reaches 1 percent (one decoy
# peptide against 151 targets is 1.3 percent), so the root pair run-experiment writes is
# header-only at the default threshold and the rows are asserted on this copy instead.
"$BIN" report --experiment-dir "$work/exp" --out-dir "$work/exp_report" --q 0.05 \
    > "$work/exp_report.log" 2>&1 || { tail -20 "$work/exp_report.log"; exit 1; }

# 5a. Match-between-runs, `mbr.strategy = second_pass` (the default): the empirical library
#     of the pooled first pass, and every run searched again on it. The fixture has almost no
#     decoy signal (2 decoy PSMs in the first pass), so the second pass extracts no decoy and
#     the first pass stands: the experiment's scored table must then be the first pass's,
#     byte for byte, which `mbr.strategy = none` writes directly. Real data, where the second
#     pass applies, is measured in docs/12.
echo "=== smoke: second-pass match-between-runs"
for f in second_pass/library/lib_precursors.parquet second_pass/library/lib_fragments.parquet \
         second_pass/library/empirical_library.json second_pass/a/psms_competed.parquet \
         second_pass/b/psms_competed.parquet first_pass/scored_combined.parquet; do
    test -s "$work/exp/$f" || { echo "second pass: $f missing"; exit 1; }
done
grep -q "second pass: empirical library" "$work/exp.log" \
    || { echo "second pass: no empirical library logged"; exit 1; }
grep -q "the second pass extracted no decoy PSM" "$work/exp.log" \
    || { tail -20 "$work/exp.log"; echo "second pass: the fixture's no-decoy fallback was not taken"; exit 1; }
"$PY" - "$cfg" "$work/exp_none.json" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1]))
c.setdefault("experiment", {}).update(parallel_runs=1, overlap_front_threads=0)
c["mbr"] = {"strategy": "none"}
json.dump(c, open(sys.argv[2], "w"), indent=2)
PYEOF
"$BIN" run-experiment --fasta test_data/fixture.fasta \
    --mzml "$work/fixture.mzML" --mzml "$work/fixture_b.mzML" \
    --run-names a --run-names b \
    --out-dir "$work/exp_none" --config "$work/exp_none.json" > "$work/exp_none.log" 2>&1 \
    || { tail -30 "$work/exp_none.log"; echo "run-experiment with mbr.strategy = none failed"; exit 1; }
[ ! -e "$work/exp_none/second_pass" ] || { echo "mbr.strategy = none ran a second pass"; exit 1; }
cmp -s "$work/exp/scored_combined.parquet" "$work/exp_none/scored_combined.parquet" \
    || { echo "the second pass's fallback is not the first pass"; exit 1; }
"$PY" - "$work/exp" <<'PYEOF'
import json, sys
m = json.load(open(sys.argv[1] + "/experiment_manifest.json"))
mbr = m["model_identities"]["mbr"]
assert mbr == "SecondPass-not-applied", mbr
assert m["experiment"]["second_pass"] is None, m["experiment"]["second_pass"]
lib = json.load(open(sys.argv[1] + "/second_pass/library/empirical_library.json"))
assert lib["entries"] > 100 and lib["targets"] == lib["entries"] and lib["decoys"] == lib["targets"], lib
print(f"    ok: empirical library {lib['entries']} entries + {lib['decoys']} paired decoys, "
      f"{lib['runs_aligned']} runs aligned; no decoy extracted, so the first pass stands")
PYEOF

# 5b. The applied second pass, the default multi-run path on real data. A second run with
#     more noise drawn from the library's fragment m/z (60 peaks per spectrum; 40 is not
#     enough) and the extraction gate open (gate_min_score 0) give the second pass chance
#     decoys, so it applies: the experiment's scored table is then the second pass's rescore,
#     and quant must read the second pass's chromatograms, whose candidate ids are the
#     empirical library's. The run passes no `--retain`, so it is also the default tier
#     (`evidence`) under an applied second pass: the first pass's per-run evidence,
#     `first_pass/` and the FASTA-built library at the root are gone, the second pass's
#     evidence and empirical library stay, and each run's MS2 peak table is thinned.
echo "=== smoke: second pass applied"
"$PY" ci/make_fixture_mzml.py \
    --precursors "$work/lib_prec.parquet" --fragments "$work/lib_frag.parquet" \
    --out "$work/fixture_noisy.mzML" --n-planted 160 --windows 8 --library-noise-peaks 60 --quiet
"$PY" - "$cfg" "$work/exp_sp.json" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1]))
c.setdefault("experiment", {}).update(parallel_runs=1, overlap_front_threads=0)
c.setdefault("extract", {})["gate_min_score"] = 0.0
json.dump(c, open(sys.argv[2], "w"), indent=2)
PYEOF
"$BIN" run-experiment --fasta test_data/fixture.fasta \
    --mzml "$work/fixture.mzML" --mzml "$work/fixture_noisy.mzML" \
    --run-names a --run-names b \
    --out-dir "$work/exp_sp" --config "$work/exp_sp.json" > "$work/exp_sp.log" 2>&1 \
    || { tail -30 "$work/exp_sp.log"; echo "run-experiment with an applied second pass failed"; exit 1; }
"$PY" - "$work/exp_sp" <<'PYEOF'
import json, sys
import pyarrow.parquet as pq
d = sys.argv[1]
m = json.load(open(d + "/experiment_manifest.json"))
assert m["model_identities"]["mbr"] == "SecondPass", m["model_identities"]["mbr"]
assert m["experiment"]["second_pass"] is not None, "experiment.second_pass is null"
lib = set(pq.read_table(d + "/second_pass/library/lib_precursors.parquet",
                        columns=["candidate_id"]).column(0).to_pylist())
n = 0
for run in ("a", "b"):
    ids = set(pq.read_table(f"{d}/{run}/peptide_quant.parquet",
                            columns=["candidate_id"]).column(0).to_pylist())
    chrom = set(pq.read_table(f"{d}/second_pass/{run}/chromatograms.parquet",
                              columns=["candidate_id"]).column(0).to_pylist())
    assert ids, f"run {run} quantified nothing"
    assert ids <= lib, f"run {run}: quantified ids outside the empirical library"
    assert ids <= chrom, f"run {run}: quantified ids without a second-pass chromatogram"
    n += len(ids)
print(f"    ok: second pass applied; {n} quantified precursors, all empirical-library ids "
      f"with second-pass chromatograms")
import os
r = m["retention"]
assert r["tier"] == "evidence" and r["second_pass"] is True, r
removed = {f["path"] for f in r["removed"]}
gone = ["first_pass/scored_combined.parquet", "fragment_library_precursors.parquet",
        "fragment_library_fragments.parquet", "peptides.parquet", "peptidoforms.parquet"]
for run in ("a", "b"):
    gone += [f"{run}/{t}" for t in ("chromatograms.parquet", "features.parquet",
                                    "psms_extracted.parquet", "run_windows.parquet",
                                    "spectra/spectra_ms1.parquet")]
    for rel in (f"second_pass/{run}/features.parquet", f"second_pass/{run}/run_windows.parquet",
                f"{run}/scored.parquet", f"{run}/cal.json", f"{run}/spectra/isolation_windows.parquet"):
        assert os.path.exists(f"{d}/{rel}"), f"the default tier removed {rel}"
    ms2 = pq.read_metadata(f"{d}/{run}/spectra/spectra_ms2.parquet").metadata
    assert ms2.get(b"mumdia.thinned") == b"apex_scans", sorted(ms2)
for rel in gone:
    assert rel in removed and not os.path.exists(f"{d}/{rel}"), f"the default tier kept {rel}"
assert not os.path.exists(f"{d}/first_pass/scored_combined.parquet")
assert os.path.exists(f"{d}/first_pass/scored_combined.parquet.report.json")
assert {f["path"] for f in r["thinned"]} == {f"{run}/spectra/spectra_ms2.parquet" for run in "ab"}
print(f"    ok: the default tier under an applied second pass: {len(removed)} files removed, "
      f"2 tables thinned, the second pass's evidence kept")
PYEOF

# 5r. `output.retain` (docs/01, "Output retention"): the same experiment at `viewer`, at
#     `evidence` and at `results`, and the single run at `results`. The fixture's second pass does not apply,
#     so the first pass's tables are the evidence: `viewer` and `evidence` keep them (`evidence`
#     without the MS1 peak table and with the MS2 peak table thinned to the apex scans of the
#     run's scored rows, which `scripts/prune_outputs.py --tier evidence --apply` must
#     reproduce on a copy of the unpruned experiment), `results` drops them
#     (most of them during the run). Every kept artifact must be byte-identical to the
#     unpruned run's, the manifest must list what went, and the experiment report must still
#     run on the pruned directory.
echo "=== smoke: output.retain"
for tier in viewer evidence results; do
    "$BIN" run-experiment --fasta test_data/fixture.fasta         --mzml "$work/fixture.mzML" --mzml "$work/fixture_b.mzML"         --run-names a --run-names b --retain "$tier"         --out-dir "$work/exp_$tier" --config "$work/exp_seq.json" > "$work/exp_$tier.log" 2>&1         || { tail -30 "$work/exp_$tier.log"; echo "run-experiment --retain $tier failed"; exit 1; }
    for f in scored_combined.parquet a/scored.parquet b/scored.parquet a/peptide_quant.parquet              b/protein_group_quant.parquet lfq_maxlfq.parquet peptides.tsv precursors.tsv proteins.tsv; do
        cmp -s "$work/exp/$f" "$work/exp_$tier/$f"             || { echo "--retain $tier changed $f"; exit 1; }
    done
done
"$BIN" report --experiment-dir "$work/exp_results" --out-dir "$work/exp_results_report" --q 0.05     > "$work/exp_results_report.log" 2>&1 || { tail -20 "$work/exp_results_report.log"; exit 1; }
for f in peptides.tsv precursors.tsv; do
    cmp -s "$work/exp_report/$f" "$work/exp_results_report/$f"         || { echo "report --experiment-dir on a pruned experiment differs ($f)"; exit 1; }
done
"$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" --retain results     --out-dir "$work/out_retain" --config "$cfg" --threads 2 > "$work/out_retain.log" 2>&1     || { tail -20 "$work/out_retain.log"; echo "run --retain results failed"; exit 1; }
for f in psms_scored.parquet peptide_quant.parquet protein_group_quant.parquet peptides.tsv precursors.tsv; do
    cmp -s "$work/out/$f" "$work/out_retain/$f" || { echo "run --retain results changed $f"; exit 1; }
done
# No `--retain`: the default must leave what `--retain evidence` leaves.
"$BIN" run-experiment --fasta test_data/fixture.fasta \
    --mzml "$work/fixture.mzML" --mzml "$work/fixture_b.mzML" --run-names a --run-names b \
    --out-dir "$work/exp_default" --config "$work/exp_seq.json" > "$work/exp_default.log" 2>&1 \
    || { tail -30 "$work/exp_default.log"; echo "run-experiment at the default tier failed"; exit 1; }
rm -rf "$work/exp_pruned"
cp -r "$work/exp" "$work/exp_pruned"
"$PY" scripts/prune_outputs.py "$work/exp_pruned" --tier evidence --apply > "$work/exp_pruned.log" 2>&1 \
    || { tail -20 "$work/exp_pruned.log"; echo "prune_outputs.py --tier evidence --apply failed"; exit 1; }
"$PY" - "$work" <<'PYEOF'
import json, os, struct, sys
import pyarrow.parquet as pq
w = sys.argv[1]
def thinned_table(d, run):
    """Check `<d>/<run>/spectra/spectra_ms2.parquet` against the unpruned run's table: the
    marker, every row and scalar column, the peak lists of the scans at the `apex_rt` (bit for
    bit) of a row of the run's scored table at run_psm_q <= 0.05, and empty lists everywhere else. Returns the table and
    the number of scans that kept their peaks."""
    path = f"{d}/{run}/spectra/spectra_ms2.parquet"
    meta = pq.read_metadata(path).metadata
    assert meta.get(b"mumdia.thinned") == b"apex_scans", (path, sorted(meta))
    assert b"mumdia.thinned" not in pq.read_metadata(f"{w}/exp/{run}/spectra/spectra_ms2.parquet").metadata
    t, full = pq.read_table(path), pq.read_table(f"{w}/exp/{run}/spectra/spectra_ms2.parquet")
    assert t.num_rows == full.num_rows and t.schema.equals(full.schema), path
    bits = lambda x: struct.pack("<d", x)
    sc = pq.read_table(f"{w}/exp/{run}/scored.parquet", columns=["apex_rt", "run_psm_q"]).to_pydict()
    apex = {bits(x) for x, q in zip(sc["apex_rt"], sc["run_psm_q"]) if q <= 0.05}
    keep = [bits(x) in apex for x in full["rt_seconds"].to_pylist()]
    assert any(keep), f"{path}: no scan is an apex scan"
    for name in full.column_names:
        if name in ("mz", "intensity", "im"):
            want = [x if k else [] for x, k in zip(full[name].to_pylist(), keep)]
            assert t[name].to_pylist() == want, f"{path}: {name}"
        else:
            assert t[name].equals(full[name]), f"{path}: {name} changed"
    return t, sum(keep)
def gone(d, rels):
    for r in rels:
        assert not os.path.exists(f"{d}/{r}"), f"{d}/{r} should have been removed"
def kept(d, rels):
    for r in rels:
        assert os.path.exists(f"{d}/{r}"), f"{d}/{r} should have been kept"
ev = ["chromatograms.parquet", "features.parquet", "psms_competed.parquet",
      "psms_extracted.parquet", "seed_psms.parquet", "run_windows.parquet"]
for tier in ("viewer", "evidence", "results"):
    d = f"{w}/exp_{tier}"
    m = json.load(open(f"{d}/experiment_manifest.json"))
    r = m["retention"]
    assert r["tier"] == tier and r["second_pass"] is False, r
    removed = {f["path"] for f in r["removed"]}
    assert "first_pass/scored_combined.parquet" in removed, removed
    gone(d, ["first_pass/scored_combined.parquet"])
    kept(d, ["first_pass/scored_combined.parquet.report.json", "a/cal.json",
             "a/seed_psms.parquet.masscal.json", "a/run_windows.parquet.report.json"])
    if tier == "viewer":
        kept(d, [f"{run}/{t}" for run in "ab" for t in ev] + ["a/spectra/spectra_ms2.parquet"])
    elif tier == "evidence":
        # `viewer` without the MS1 peak table, which the manifest records under its own class,
        # and with the MS2 peak table thinned in place, which it records under `thinned`
        kept(d, [f"{run}/{t}" for run in "ab" for t in ev]
             + ["a/spectra/isolation_windows.parquet", "a/spectra/spectra_ms2.parquet.report.json"])
        gone(d, [f"{run}/spectra/spectra_ms1.parquet" for run in "ab"])
        peaks = {f["path"] for f in r["removed"] if f["class"] == "spectra"}
        assert peaks == {f"{run}/spectra/spectra_ms1.parquet" for run in "ab"}, peaks
        thinned = {f["path"]: f for f in r["thinned"]}
        assert set(thinned) == {f"{run}/spectra/spectra_ms2.parquet" for run in "ab"}, thinned
        assert not set(thinned) & removed
        arts = {a["path"].replace(os.sep, "/"): a["content_hash"] for a in m["artifacts"].values()}
        for run in "ab":
            rel = f"{run}/spectra/spectra_ms2.parquet"
            t, n_kept = thinned_table(d, run)
            rec = thinned[rel]
            assert (rec["scans"], rec["scans_kept"]) == (t.num_rows, n_kept), rec
            assert rec["bytes_after"] == os.path.getsize(f"{d}/{rel}"), rec
            assert rec["bytes_before"] == os.path.getsize(f"{w}/exp/{rel}"), rec
            full_hash = [h for p_, h in arts.items() if p_.endswith(f"exp_evidence/{rel}")]
            assert rec.get("content_hash") == (full_hash[0] if full_hash else None), (rel, rec)
            stats = json.load(open(f"{d}/{rel}.report.json"))["stats"]
            assert stats["thinned"] == "apex_scans" and stats["thinned_scans_kept"] == n_kept, stats
            # The script on a copy of the unpruned experiment: a table of equal content.
            p = f"{w}/exp_pruned"
            gone(p, [f"{run}/spectra/spectra_ms1.parquet"])
            assert thinned_table(p, run)[0].equals(t), f"{rel}: the script's table differs"
            print(f"    ok: {rel}: {n_kept} of {t.num_rows} scans keep their peaks; "
                  f"the engine's and the script's thinned tables are equal")
        pruned = json.load(open(f"{w}/exp_pruned/pruned.json"))["prunes"][-1]
        assert {f["path"] for f in pruned["thinned"]} == set(thinned), pruned["thinned"]
    else:
        gone(d, [f"{run}/{t}" for run in "ab" for t in ev] + ["a/spectra/spectra_ms2.parquet"])
        assert {f"a/{t}" for t in ev} <= removed, removed
        kept(d, ["a/spectra/spectra_ms2.parquet.report.json"])
    assert tier == "evidence" or "thinned" not in r, r["thinned"]
    assert m["config_hash"] == json.load(open(f"{w}/exp/experiment_manifest.json"))["config_hash"]
    print(f"    ok: --retain {tier}: {len(removed)} files removed, {r['bytes_freed']} bytes freed")
# The default tier is `evidence`: the same retention block and the same files.
files = lambda d: sorted(os.path.relpath(os.path.join(p, n), d).replace(os.sep, "/")
                         for p, _, ns in os.walk(d) for n in ns)
dflt, evid = f"{w}/exp_default", f"{w}/exp_evidence"
assert files(dflt) == files(evid), sorted(set(files(dflt)) ^ set(files(evid)))
md, me = (json.load(open(f"{x}/experiment_manifest.json")) for x in (dflt, evid))
assert md["retention"] == me["retention"], "the default tier's retention block is not evidence's"
assert md["config_hash"] == me["config_hash"]
for rel in ("scored_combined.parquet", "a/scored.parquet", "a/chromatograms.parquet",
            "a/features.parquet", "a/spectra/spectra_ms2.parquet", "b/peptide_quant.parquet"):
    assert open(f"{dflt}/{rel}", "rb").read() == open(f"{evid}/{rel}", "rb").read(), rel
assert "retention" not in json.load(open(f"{w}/exp/experiment_manifest.json"))
print(f"    ok: run-experiment without --retain is --retain evidence ({len(files(dflt))} files)")
s = json.load(open(f"{w}/out_retain/manifest.json"))
assert s["retention"]["tier"] == "results", s.get("retention")
gone(f"{w}/out_retain", ev + ["spectra/spectra_ms2.parquet"])
kept(f"{w}/out_retain", ["psms_scored.parquet", "cal.json", "manifest.json"])
assert "retention" not in json.load(open(f"{w}/out/manifest.json"))
print(f"    ok: run --retain results removed {len(s['retention']['removed'])} files")
PYEOF

# 5n. Run names (`experiment.run_naming`, CompOmics/MuMDIA#274). Every other experiment arm
#     passes --run-names; this one does not, so the default is exercised: the runs are named
#     after their input files (`fixture`, `fixture_b`), the manifest maps each name to its
#     input, and every table is the explicitly named experiment's, byte for byte, because a
#     name labels paths and columns and never a value. `run_naming = "index"` gives r0, r1
#     and no `run_inputs`. check_smoke.py asserts the named arm (--experiment-named).
echo "=== smoke: run names from the inputs"
"$BIN" run-experiment --fasta test_data/fixture.fasta \
    --mzml "$work/fixture.mzML" --mzml "$work/fixture_b.mzML" \
    --out-dir "$work/exp_named" --config "$work/exp_seq.json" > "$work/exp_named.log" 2>&1 \
    || { tail -30 "$work/exp_named.log"; echo "run-experiment without --run-names failed"; exit 1; }
"$BIN" report --experiment-dir "$work/exp_named" --out-dir "$work/exp_named_report" \
    > "$work/exp_named_report.log" 2>&1 || { tail -20 "$work/exp_named_report.log"; exit 1; }
"$PY" - "$work/exp_seq.json" "$work/exp_index.json" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1]))
c.setdefault("experiment", {})["run_naming"] = "index"
json.dump(c, open(sys.argv[2], "w"), indent=2)
PYEOF
"$BIN" run-experiment --fasta test_data/fixture.fasta \
    --mzml "$work/fixture.mzML" --mzml "$work/fixture_b.mzML" \
    --out-dir "$work/exp_index" --config "$work/exp_index.json" > "$work/exp_index.log" 2>&1 \
    || { tail -30 "$work/exp_index.log"; echo "run-experiment with run_naming = index failed"; exit 1; }
for f in scored_combined.parquet lfq_maxlfq.parquet; do
    cmp -s "$work/exp/$f" "$work/exp_index/$f" || { echo "run_naming = index changed $f"; exit 1; }
done
for r in 0 1; do
    ab=$([ "$r" = 0 ] && echo a || echo b)
    for f in scored.parquet peptide_quant.parquet protein_group_quant.parquet; do
        cmp -s "$work/exp/$ab/$f" "$work/exp_index/r$r/$f" \
            || { echo "run_naming = index: r$r/$f differs from $ab/$f"; exit 1; }
    done
done
"$PY" - "$work" <<'PYEOF'
import json, sys
w = sys.argv[1]
m = json.load(open(f"{w}/exp_index/experiment_manifest.json"))
ref = json.load(open(f"{w}/exp/experiment_manifest.json"))
assert m["experiment"]["runs"] == ["r0", "r1"], m["experiment"]["runs"]
assert "run_inputs" not in m["experiment"] and "run_inputs" not in ref["experiment"]
assert m["config_hash"] == ref["config_hash"], (m["config_hash"], ref["config_hash"])
print("    ok: run_naming = index names the runs r0, r1, same tables and configuration hash")
PYEOF

# 5q. `quant.fragment_detail`: the single run and the two-run experiment with the key on.
#     Each run's final quant writes quant_fragments.parquet beside its peptide_quant and the
#     manifest records it; every other table is the plain search's, byte for byte, and no
#     plain search writes the table. The default rule, pattern_fit, needs three runs for its
#     dispersion, so the single run and the two-run experiment both quantify with its
#     fallback, `predicted` top 3: the selected areas, summed in rank order, are each
#     quantity exactly.
echo "=== smoke: quant.fragment_detail"
"$PY" - "$cfg" "$work/qf.json" "$work/exp_seq.json" "$work/exp_qf.json" <<'PYEOF'
import json, sys
for src, dst in ((sys.argv[1], sys.argv[2]), (sys.argv[3], sys.argv[4])):
    c = json.load(open(src, encoding="utf-8"))
    c.setdefault("quant", {})["fragment_detail"] = True
    json.dump(c, open(dst, "w", encoding="utf-8"), indent=2)
PYEOF
"$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" \
    --out-dir "$work/out_qf" --config "$work/qf.json" --threads 2 > "$work/qf.log" 2>&1 \
    || { tail -30 "$work/qf.log"; echo "the run with quant.fragment_detail failed"; exit 1; }
"$BIN" run-experiment --fasta test_data/fixture.fasta \
    --mzml "$work/fixture.mzML" --mzml "$work/fixture_b.mzML" \
    --run-names a --run-names b \
    --out-dir "$work/exp_qf" --config "$work/exp_qf.json" > "$work/exp_qf.log" 2>&1 \
    || { tail -30 "$work/exp_qf.log"; echo "run-experiment with quant.fragment_detail failed"; exit 1; }
for f in psms_scored.parquet peptide_quant.parquet protein_group_quant.parquet \
         fragment_quant.parquet peptides.tsv precursors.tsv proteins.tsv; do
    cmp -s "$work/out/$f" "$work/out_qf/$f" \
        || { echo "quant.fragment_detail changed $f"; exit 1; }
done
for f in scored_combined.parquet a/peptide_quant.parquet b/peptide_quant.parquet \
         a/protein_group_quant.parquet b/protein_group_quant.parquet lfq_maxlfq.parquet \
         peptides.tsv precursors.tsv proteins.tsv; do
    cmp -s "$work/exp/$f" "$work/exp_qf/$f" \
        || { echo "quant.fragment_detail changed the experiment's $f"; exit 1; }
done
for f in out/quant_fragments.parquet exp/a/quant_fragments.parquet exp/b/quant_fragments.parquet; do
    [ ! -e "$work/$f" ] || { echo "a search without quant.fragment_detail wrote $f"; exit 1; }
done
"$PY" - "$work" <<'PYEOF'
import json, math, os, sys
import pyarrow.parquet as pq
work = sys.argv[1]
def check(ok, what):
    if not ok:
        sys.exit("quant.fragment_detail: " + what)
single = json.load(open(os.path.join(work, "out_qf", "manifest.json"), encoding="utf-8"))
exp = json.load(open(os.path.join(work, "exp_qf", "experiment_manifest.json"), encoding="utf-8"))
check("quant_fragments" not in json.load(open(os.path.join(work, "out", "manifest.json"),
      encoding="utf-8"))["artifacts"], "the plain run's manifest records quant_fragments")
cases = [(os.path.join(work, "out_qf"), single["artifacts"]["quant_fragments"])]
for run in ("a", "b"):
    cases.append((os.path.join(work, "exp_qf", run), exp["artifacts"][f"quant_fragments[{run}]"]))
total = 0
for d, rec in cases:
    path = os.path.join(d, "quant_fragments.parquet")
    report = json.load(open(path + ".report.json", encoding="utf-8"))
    check(rec["schema_name"] == "quant_fragments" and rec["schema_version"] == 2,
          f"{d}: the manifest records {rec['schema_name']} v{rec['schema_version']}")
    check(rec["content_hash"] == report["content_hash"], f"{d}: manifest and report hashes differ")
    qf = pq.read_table(path).to_pylist()
    check([r["candidate_id"] for r in qf] == sorted(r["candidate_id"] for r in qf),
          f"{d}: not sorted by candidate_id")
    # v2: the apex intensity is the raw trace value at the candidate's apex, so a fragment
    # with a positive area was observed and must carry one.
    check(all("apex_intensity" in r for r in qf), f"{d}: v2 without an apex_intensity column")
    bad = [r for r in qf if r["area"] > 0.0
           and not (isinstance(r["apex_intensity"], float) and math.isfinite(r["apex_intensity"]))]
    check(not bad, f"{d}: {len(bad)} fragments with a positive area and no finite apex intensity")
    check(any(r["apex_intensity"] for r in qf), f"{d}: every apex intensity is null or zero")
    by = {}
    for r in qf:
        by.setdefault(r["candidate_id"], []).append(r)
    pq_rows = pq.read_table(os.path.join(d, "peptide_quant.parquet"),
                            columns=["candidate_id", "quantity", "n_fragments_used"]).to_pylist()
    n = 0
    for row in pq_rows:
        if row["quantity"] is None:
            continue
        rows = by.get(row["candidate_id"])
        check(rows is not None, f"{d}: quantified candidate {row['candidate_id']} has no rows")
        check(all(r["rule"] == "predicted" and r["weight"] == 1.0 for r in rows),
              f"{d}: candidate {row['candidate_id']} is not under the predicted fallback")
        sel = sorted((r for r in rows if r["selected"]), key=lambda r: r["rank"])
        check(len(sel) == row["n_fragments_used"],
              f"{d}: candidate {row['candidate_id']} selects {len(sel)} fragments, "
              f"n_fragments_used {row['n_fragments_used']}")
        q = 0.0
        for r in sel:
            q += r["weight"] * r["area"]
        check(q == row["quantity"],
              f"{d}: candidate {row['candidate_id']}: {q!r} against quantity {row['quantity']!r}")
        n += 1
    check(n > 50, f"{d}: only {n} quantified candidates")
    total += n
print(f"    ok: {total} quantities over {len(cases)} runs reproduced exactly from the selected "
      "fragments; every other table unchanged")
PYEOF

# Long precursor reports, alone and together. Keep the existing wide reports intact.
"$BIN" report --experiment-dir "$work/exp_qf" --long-tsv --out-dir "$work/long"
test ! -e "$work/long/precursors_long.parquet"
cp "$work/long/precursors_long.tsv" "$work/standard_before.tsv"
"$BIN" report --experiment-dir "$work/exp_qf" --long-parquet --out-dir "$work/long"
cp "$work/long/precursors_long.parquet" "$work/standard_before.parquet"
"$BIN" report --experiment-dir "$work/exp_qf" --long-parquet --long-tsv --include-fragments --out-dir "$work/long"
cmp "$work/standard_before.parquet" "$work/long/precursors_long.parquet"
cmp "$work/standard_before.tsv" "$work/long/precursors_long.tsv"
"$BIN" report --experiment-dir "$work/exp" --long-tsv --include-fragments --out-dir "$work/long_plain"
test ! -e "$work/long_plain/precursors_long_fragments.parquet"
"$BIN" report --experiment-dir "$work/exp" --long-parquet --include-fragments --out-dir "$work/long_plain"
if "$BIN" report --experiment-dir "$work/exp" --include-fragments --out-dir "$work/no_format"; then
    echo "expected --include-fragments to require --long-tsv or --long-parquet"
    exit 1
fi
for f in peptides.tsv precursors.tsv proteins.tsv; do
    cmp "$work/exp_qf/$f" "$work/long/$f"
done
"$PY" - "$work" "$BIN" <<'PYEOF'
import json
import shutil
import subprocess
import sys
from pathlib import Path
import pyarrow.parquet as pq
root = Path(sys.argv[1])
basic = pq.read_table(root / "long" / "precursors_long.parquet")
detailed = pq.read_table(root / "long" / "precursors_long_fragments.parquet")
plain = pq.read_table(root / "long_plain" / "precursors_long_fragments.parquet")
assert not (root / "long_plain" / "precursors_long.parquet").exists()
assert basic.num_rows > 100 and basic.equals(detailed.select(basic.column_names))
assert basic.column_names == [
    "run", "stripped_sequence", "peptidoform", "charge", "protein", "protein_ids",
    "protein_names", "genes", "run_score", "run_q_value", "global_q_value", "quantity",
    "quantity_normalised", "normalisation_log2_shift", "integration_lo_rt",
    "integration_apex_rt", "integration_hi_rt", "n_fragments_used", "quant_status",
]
optional = ["fragment_name", "fragment_area", "fragment_apex_intensity", "fragment_selected", "rollup_method"]
assert detailed.column_names == basic.column_names + optional
assert plain.num_rows > 0 and all(plain[k].null_count == plain.num_rows for k in optional)

def check_cell(text, value):
    if value is None:
        assert text == ""
    elif isinstance(value, list):
        items = text.split(";") if value else []
        assert len(items) == len(value)
        for item, expected in zip(items, value):
            check_cell(item, expected)
    elif isinstance(value, float):
        assert float(text) == value
    else:
        assert text == (str(value).lower() if isinstance(value, bool) else str(value))

def check_tsv(parquet, path):
    with path.open(encoding="utf-8") as fh:
        assert next(fh).rstrip("\n").split("\t") == parquet.column_names
        for row in parquet.to_pylist():
            cells = next(fh).rstrip("\n").split("\t")
            assert len(cells) == parquet.num_columns
            for cell, name in zip(cells, parquet.column_names):
                check_cell(cell, row[name])
        assert not fh.read()

check_tsv(basic, root / "long/precursors_long.tsv")
check_tsv(detailed, root / "long/precursors_long_fragments.tsv")
check_tsv(plain, root / "long_plain/precursors_long_fragments.tsv")

seen = set()
for run in ("a", "b"):
    base = root / "exp_qf" / run
    raw = pq.read_table(base / "peptide_quant.parquet").to_pylist()
    norm = pq.read_table(base / "peptide_quant_normalised.parquet").to_pylist()
    quant = {(q["peptidoform"], q["charge"]): (q, n) for q, n in zip(raw, norm)}
    fragments = {}
    for f in pq.read_table(base / "quant_fragments.parquet").to_pylist():
        fragments.setdefault(f["candidate_id"], []).append(f)
    for r in detailed.to_pylist():
        if r["run"] != run:
            continue
        key = (r["peptidoform"], r["charge"])
        assert (run, key) not in seen
        seen.add((run, key))
        q, n = quant[key]
        assert r["quantity"] == q["quantity"] and r["quantity_normalised"] == n["quantity_normalised"]
        assert r["protein"] == q["protein_group"].split(";")
        fs = fragments[q["candidate_id"]]
        assert r["fragment_name"] == [f["fragment_name"] for f in fs]
        assert r["fragment_area"] == [f["area"] for f in fs]
        assert r["fragment_selected"] == [f["selected"] for f in fs]
        assert r["fragment_apex_intensity"] == [f["apex_intensity"] for f in fs]
        assert r["rollup_method"] == fs[0]["rule"]
assert len(seen) == detailed.num_rows

# Prune one table in each run. Candidate IDs overlap between runs, so an
# unrelated file at the experiment root would silently supply valid-looking data.
partial = root / "long_partial"
partial.mkdir(exist_ok=True)
manifest = json.loads((root / "exp_qf" / "experiment_manifest.json").read_text(encoding="utf-8"))
record = manifest["artifacts"]["quant_fragments[a]"]
name = "quant_fragments.parquet"
source = root / "exp_qf" / "a" / name
shutil.copyfile(source, partial / name)
record["path"] = str(partial / "gone" / "a" / name)
norms = manifest["experiment"]["cross_run_normalisation"]["peptide_quants_normalised"]
norms[1] = str(partial / "gone" / "b" / "peptide_quant_normalised.parquet")

def report(case, error=None):
    (partial / "experiment_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    out = partial / case
    result = subprocess.run([sys.argv[2], "report", "--experiment-dir", str(partial),
                             "--out-dir", str(out), "--long-parquet", "--long-tsv", "--include-fragments"],
                            text=True, capture_output=True)
    if error:
        assert result.returncode != 0 and error in result.stderr, result.stderr
        assert "reading precursor quantities for a" in result.stderr
        assert not (out / "precursors_long_fragments.tsv").exists()
        assert not (out / "precursors_long_fragments.parquet").exists()
        return
    assert result.returncode == 0, result.stderr
    table = pq.read_table(out / "precursors_long_fragments.parquet")
    assert table.num_rows == detailed.num_rows
    check_tsv(table, out / "precursors_long_fragments.tsv")
    return table.to_pylist()

expected = detailed.to_pylist()
for row in expected:
    if row["run"] == "b":
        row["quantity_normalised"] = row["normalisation_log2_shift"] = None
missing = report("missing")
for row, original in zip(missing, expected):
    if row["run"] == "a":
        assert row == {**original, **dict.fromkeys(optional)}
    else:
        assert row == original

# Moving the actual file is safe. A different hash at the relocated path is not.
moved = partial / "a" / name
moved.parent.mkdir(exist_ok=True)
shutil.copyfile(source, moved)
assert report("relocated") == expected
pq.write_table(pq.read_table(source).drop(["apex_intensity"]), moved)
assert report("stale") == missing
record["path"] = str(moved)
record.pop("content_hash")
report("invalid_v2", "quant_fragments v2 requires apex_intensity")
record["schema_version"] = 1
for row in expected:
    if row["run"] == "a":
        row["fragment_apex_intensity"] = None
assert report("legacy_v1") == expected

# Prozor is opt-in. The detailed precursor rows keep their original matches.
assert not (root / "long" / "proteins_long.parquet").exists()
dest = root / "prozor"
base_command = [sys.argv[2], "report", "--experiment-dir", str(root / "exp_qf")]
command = base_command + ["--out-dir", str(dest)]
assert subprocess.run(command + ["--long-tsv", "--protein-rollups", "rlm"], capture_output=True).returncode != 0
command += ["--protein-inference", "prozor"]
subprocess.run(command + ["--long-parquet", "--long-tsv", "--include-fragments"], check=True)
ions = pq.read_table(dest / "precursors_long_fragments.parquet")
groups = pq.read_table(dest / "proteins_long.parquet")
check_tsv(ions, dest / "precursors_long_fragments.tsv")
check_tsv(groups, dest / "proteins_long.tsv")
for table in (ions, groups):
    assert b"mumdia.schema_version" not in (table.schema.metadata or {})
assert ions.drop(["protein_group"]).equals(detailed)
assert groups.column_names == [
    "run", "protein_group", "component_id", "protein", "subsumed_proteins", "protein_ids", "protein_names", "genes",
    "pg_q_value", "global_pg_q_value", "pg_maxlfq", "pg_rlm", "pg_medpolish", "pg_maxlfq_r2",
    "pg_rlm_r2", "pg_medpolish_r2", "n_peptides", "n_precursors"]
pairs = {(g["run"], g["protein_group"]): g for g in groups.to_pylist()}
assert len(pairs) == groups.num_rows > 0
assignments = {}
for row in ions.to_pylist():
    key = row["protein_group"]
    assert assignments.setdefault(row["stripped_sequence"], key) == key
    assert (row["run"], key) in pairs
for (run, key), group in pairs.items():
    assert group["protein"] == key.split(";")
    assert not set(group["protein"]).intersection(group["subsumed_proteins"])
    assert (group["component_id"] is not None) == (group["n_precursors"] > 0)
    assert (group["pg_medpolish"] is not None) == (group["n_precursors"] > 0)
    assert group["pg_q_value"] is None and group["global_pg_q_value"] is None
    assert (group["pg_rlm"] is not None) == (group["n_precursors"] > 0)
    assert (group["pg_maxlfq"] is not None) == (group["n_precursors"] > 0)
    assert 0 <= group["n_peptides"] <= group["n_precursors"]
methods = {"rlm", "maxlfq", "medpolish"}
for method in sorted(methods):
    subprocess.run(command + ["--long-parquet", "--protein-rollups", method], check=True)
    one = pq.read_table(dest / "proteins_long.parquet")
    for suffix in ("", "_r2"):
        name = "pg_" + method + suffix
        assert one[name].equals(groups[name])
        for other in methods - {method}:
            assert one["pg_" + other + suffix].null_count == groups.num_rows
solo = root / "protein_text"
subprocess.run(base_command + ["--out-dir", str(solo), "--protein-inference", "prozor", "--long-tsv"], check=True)
assert not (solo / "proteins_long.parquet").exists()
check_tsv(groups, solo / "proteins_long.tsv")

# Pout2Prot writes the same tables on its own groups. Without Occam's razor a group holds every
# protein connected by shared peptides and removes none, so there are at most as many groups as
# under Prozor or under Occam's razor, which can only split them.
counts = {"prozor": len({key for _, key in pairs})}
for method in ("pout2prot_anti_occam", "pout2prot_occam"):
    other = root / method
    subprocess.run(base_command + ["--out-dir", str(other), "--protein-inference", method, "--long-parquet"], check=True)
    table = pq.read_table(other / "proteins_long.parquet")
    assert table.column_names == groups.column_names
    keys = {(g["run"], g["protein_group"]) for g in table.to_pylist()}
    assigned = {}
    for row in pq.read_table(other / "precursors_long.parquet").to_pylist():
        key = row["protein_group"]
        assert assigned.setdefault(row["stripped_sequence"], key) == key
        assert (row["run"], key) in keys
    assert set(assigned) == set(assignments)
    for g in table.to_pylist():
        assert g["protein"] == g["protein_group"].split(";")
        assert not set(g["protein"]).intersection(g["subsumed_proteins"])
        assert method == "pout2prot_occam" or g["subsumed_proteins"] == []
    counts[method] = len({key for _, key in keys})
assert 0 < counts["pout2prot_anti_occam"] <= min(counts["prozor"], counts["pout2prot_occam"]), counts

# Fail before any writer opens, even if a long output aliases a wide report input.
def rejected_report(case, expected):
    folder = (root / ("reject_" + case)).resolve()
    folder.mkdir()
    data = json.loads((root / "exp_qf" / "experiment_manifest.json").read_text(encoding="utf-8"))
    exp = data["experiment"]
    if case in ("duplicate", "case_only"):
        exp["runs"][1] = "a" if case == "duplicate" else "A"
    elif case == "localisation":
        target = folder / "precursors_long.tsv"
        target.write_bytes(b"localisation input")
        exp["localisation"] = [str(target)]
    else:
        target = folder / case
        shutil.copyfile(exp["lfq"], target)
        exp["lfq"] = str(target)
    (folder / "experiment_manifest.json").write_text(json.dumps(data), encoding="utf-8")
    def snapshot():
        return {f.name: f.read_bytes() for f in folder.iterdir()}
    before = snapshot()
    result = subprocess.run([sys.argv[2], "report", "--experiment-dir", str(folder),
                             "--long-parquet", "--long-tsv", "--protein-inference", "prozor"],
                            text=True, capture_output=True)
    assert result.returncode != 0 and expected in result.stderr, result.stderr
    assert snapshot() == before

for case in ("proteins_long.parquet", "proteins.tsv", "localisation"):
    rejected_report(case, "refusing to write the output over its own input")
rejected_report("duplicate", "--run-names must be unique")
rejected_report("case_only", "differ only in case")
PYEOF

# 5b. The same experiment with `experiment.parallel_runs = 2`, and one whose second run
#     cannot be converted.
#
#     An ungrouped run-experiment runs in three phases: convert every run, seed every run
#     against ONE shared seed library, then continue each run's chain. With
#     parallel_runs > 1 the converts, the seeds (all reading the one lent library) and the
#     chains run concurrently, which nothing else exercises. Every stage is deterministic
#     and reads only its own run's inputs, so every parquet and TSV must be the sequential
#     experiment's, byte for byte (the report JSONs and manifests carry wall clocks and
#     are left out). Then the documented consequence of the phase order: a conversion
#     failure of run 2 stops the experiment before run 1 is seeded or extracted, under
#     both settings.
echo "=== smoke: run-experiment with parallel_runs = 2, and a failing conversion"
"$PY" - "$cfg" "$work/exp_par.json" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1]))
c.setdefault("experiment", {})["parallel_runs"] = 2
json.dump(c, open(sys.argv[2], "w"), indent=2)
PYEOF
# `--retain all` on the experiments of this arm: every table a scheduler writes is compared,
# the intermediates and `first_pass/` included, which the default tier removes.
"$BIN" run-experiment --fasta test_data/fixture.fasta \
    --mzml "$work/fixture.mzML" --mzml "$work/fixture_b.mzML" \
    --run-names a --run-names b --retain all \
    --out-dir "$work/exp_par" --config "$work/exp_par.json" > "$work/exp_par.log" 2>&1 \
    || { tail -30 "$work/exp_par.log"; echo "run-experiment with parallel_runs = 2 failed"; exit 1; }
grep -q "per-run chains in parallel" "$work/exp_par.log" \
    || { echo "parallel_runs = 2 did not take the parallel path"; exit 1; }
(cd "$work/exp" && find . -type f \( -name '*.parquet' -o -name '*.tsv' \) | sort) \
    > "$work/exp_files.txt"
(cd "$work/exp_par" && find . -type f \( -name '*.parquet' -o -name '*.tsv' \) | sort) \
    > "$work/exp_par_files.txt"
diff "$work/exp_files.txt" "$work/exp_par_files.txt" > /dev/null \
    || { echo "parallel_runs = 2 wrote a different set of tables"; \
         diff "$work/exp_files.txt" "$work/exp_par_files.txt"; exit 1; }
n_tables=0
while read -r f; do
    cmp -s "$work/exp/$f" "$work/exp_par/$f" \
        || { echo "parallel_runs = 2 changed $f"; exit 1; }
    n_tables=$((n_tables + 1))
done < "$work/exp_files.txt"
[ "$n_tables" -ge 20 ] \
    || { echo "only $n_tables experiment tables compared; expected at least 20"; exit 1; }
# `parallel_runs = "auto"`: the other scheduler (one run per 16 threads, each chain in a
# thread pool of its own, pulled from a queue), over THREE runs against a three-run
# sequential experiment. At --threads 32 the plan is two at once in two 16-thread pools.
# On Linux the first conversion, seed and chain each run alone to be measured, so a third
# run is what leaves two for the pooled path to run concurrently; elsewhere (no memory
# reading to bound it) auto runs one chain at a time and says so. Every table must still be
# the sequential experiment's.
cp "$work/fixture.mzML" "$work/fixture_c.mzML"
"$BIN" run-experiment --fasta test_data/fixture.fasta \
    --mzml "$work/fixture.mzML" --mzml "$work/fixture_b.mzML" --mzml "$work/fixture_c.mzML" \
    --run-names a --run-names b --run-names c --retain all \
    --out-dir "$work/exp3" --config "$work/exp_seq.json" > "$work/exp3.log" 2>&1 \
    || { tail -30 "$work/exp3.log"; echo "the three-run sequential experiment failed"; exit 1; }
"$PY" - "$cfg" "$work/exp_auto.json" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1]))
c.setdefault("experiment", {})["parallel_runs"] = "auto"
json.dump(c, open(sys.argv[2], "w"), indent=2)
PYEOF
"$BIN" run-experiment --fasta test_data/fixture.fasta \
    --mzml "$work/fixture.mzML" --mzml "$work/fixture_b.mzML" --mzml "$work/fixture_c.mzML" \
    --run-names a --run-names b --run-names c --threads 32 --retain all \
    --out-dir "$work/exp_auto" --config "$work/exp_auto.json" > "$work/exp_auto.log" 2>&1 \
    || { tail -30 "$work/exp_auto.log"; echo "run-experiment with parallel_runs = auto failed"; exit 1; }
case "$(uname -s)" in
    Linux|MINGW*|MSYS*|CYGWIN*)
        grep "each in a pool of its own (parallel_runs = auto)" "$work/exp_auto.log" \
            | grep -q "parallel_runs=2" \
            || { grep "parallel_runs" "$work/exp_auto.log"; \
                 echo "parallel_runs = auto did not run two chains at once in their own pools"; exit 1; }
        ;;
    *)
        grep -q "no memory reading on this platform, so one run at a time" "$work/exp_auto.log" \
            || { grep "parallel_runs" "$work/exp_auto.log"; \
                 echo "parallel_runs = auto without a memory reading did not run one chain at a time"; exit 1; }
        ;;
esac
(cd "$work/exp3" && find . -type f \( -name '*.parquet' -o -name '*.tsv' \) | sort) \
    > "$work/exp3_files.txt"
(cd "$work/exp_auto" && find . -type f \( -name '*.parquet' -o -name '*.tsv' \) | sort) \
    > "$work/exp_auto_files.txt"
diff "$work/exp3_files.txt" "$work/exp_auto_files.txt" > /dev/null \
    || { echo "parallel_runs = auto wrote a different set of tables"; \
         diff "$work/exp3_files.txt" "$work/exp_auto_files.txt"; exit 1; }
n_auto=0
while read -r f; do
    cmp -s "$work/exp3/$f" "$work/exp_auto/$f" \
        || { echo "parallel_runs = auto changed $f"; exit 1; }
    n_auto=$((n_auto + 1))
done < "$work/exp3_files.txt"
printf 'this is not an mzML file\n' > "$work/fixture_bad.mzML"
for exp_cfg in "$work/exp_seq.json" "$work/exp_par.json" "$work/exp_auto.json"; do
    rm -rf "$work/exp_fail"
    # auto sizes from the thread budget, so give it the budget that runs two at once.
    threads_arg=()
    if [ "$exp_cfg" = "$work/exp_auto.json" ]; then threads_arg=(--threads 32); fi
    if "$BIN" run-experiment --fasta test_data/fixture.fasta \
        --mzml "$work/fixture.mzML" --mzml "$work/fixture_bad.mzML" \
        --run-names a --run-names b ${threads_arg[@]+"${threads_arg[@]}"} \
        --out-dir "$work/exp_fail" --config "$exp_cfg" > "$work/exp_fail.log" 2>&1; then
        echo "run-experiment accepted an mzML it cannot convert ($exp_cfg)"; exit 1
    fi
    grep -q "fixture_bad.mzML" "$work/exp_fail.log" \
        || { tail -20 "$work/exp_fail.log"; echo "the failure does not name the bad file"; exit 1; }
    test -s "$work/exp_fail/a/spectra/spectra_ms2.parquet" \
        || { echo "run a was not converted before run b failed ($exp_cfg)"; exit 1; }
    for f in seed_psms.parquet psms_extracted.parquet; do
        [ ! -e "$work/exp_fail/a/$f" ] \
            || { echo "run a reached $f although run b's conversion failed ($exp_cfg)"; exit 1; }
    done
done
echo "    ok: $n_tables tables byte-identical under parallel_runs = 2, $n_auto over three runs under auto; a failed conversion stops before any seed"

# 5v. The normalisation scope (`quant.normalisation_scope`, CompOmics/MuMDIA#275). The three-run
#     experiment above runs at the default scope `all`; here the same three runs come from a
#     sample sheet that puts a and b in condition A and c in condition B, under `condition`.
#     The scope acts after quantification, so every scored and per-run quant table is the
#     default experiment's, byte for byte; the size-factor table lists each run with its
#     condition, the lone run of B keeps factor 1, the two of A have geometric mean 1, and the
#     conditions are part of the configuration hash. The fixture's runs are copies of one
#     file, so the factors are 1 under every scope; the kernel is then checked through
#     `quant-lfq` on a copy of run c at twice the quantity, where the three scopes differ.
#     Under `condition` the default stable-set normalisation, estimated over every run, is
#     left out and the rest of the recipe (profile window, pattern fit, background) kept: the
#     manifest and each quant report record that replacement, and the default experiment
#     records none.
echo "=== smoke: normalisation scope per condition"
printf 'file\tname\tcondition\nfixture.mzML\ta\tA\nfixture_b.mzML\tb\tA\nfixture_c.mzML\tc\tB\n' \
    > "$work/exp_sheet.tsv"
"$PY" - "$work/exp_seq.json" "$work/exp_cond.json" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1]))
c.setdefault("quant", {})["normalisation_scope"] = "condition"
json.dump(c, open(sys.argv[2], "w"), indent=2)
PYEOF
"$BIN" run-experiment --fasta test_data/fixture.fasta --sample-sheet "$work/exp_sheet.tsv" \
    --out-dir "$work/exp_cond" --config "$work/exp_cond.json" > "$work/exp_cond.log" 2>&1 \
    || { tail -30 "$work/exp_cond.log"; echo "run-experiment with a sample sheet and normalisation_scope = condition failed"; exit 1; }
for f in scored_combined.parquet a/scored.parquet c/scored.parquet a/peptide_quant.parquet \
         b/peptide_quant.parquet c/protein_group_quant.parquet; do
    cmp -s "$work/exp3/$f" "$work/exp_cond/$f" \
        || { echo "normalisation_scope = condition changed $f"; exit 1; }
done
# Every run must have a condition under `condition`, and --condition takes one per --mzml.
if "$BIN" run-experiment --fasta test_data/fixture.fasta \
    --mzml "$work/fixture.mzML" --mzml "$work/fixture_b.mzML" --run-names a --run-names b \
    --out-dir "$work/exp_cond_fail" --config "$work/exp_cond.json" > "$work/exp_cond_fail.log" 2>&1; then
    echo "normalisation_scope = condition ran without conditions"; exit 1
fi
grep -q "these runs have none" "$work/exp_cond_fail.log" \
    || { tail -5 "$work/exp_cond_fail.log"; echo "the missing conditions are not named"; exit 1; }
if "$BIN" run-experiment --fasta test_data/fixture.fasta \
    --mzml "$work/fixture.mzML" --mzml "$work/fixture_b.mzML" --condition A \
    --out-dir "$work/exp_cond_fail" --config "$work/exp_seq.json" > "$work/exp_cond_fail.log" 2>&1; then
    echo "run-experiment accepted one --condition for two runs"; exit 1
fi
grep -q "\-\-condition has 1 entries but there are 2 runs" "$work/exp_cond_fail.log" \
    || { tail -5 "$work/exp_cond_fail.log"; echo "the --condition count is not checked"; exit 1; }
# The kernel through `quant-lfq`: the cross-run LFQ of the experiment again from its own
# peptide_quant tables (byte-identical), then run c at twice the quantity under each scope.
"$BIN" quant-lfq --inputs "$work/exp_cond/a/peptide_quant.parquet" \
    "$work/exp_cond/b/peptide_quant.parquet" "$work/exp_cond/c/peptide_quant.parquet" \
    --condition A --condition A --condition B --out "$work/lfq_cond_again.parquet" \
    > "$work/lfq_cond_again.log" 2>&1 || { tail -20 "$work/lfq_cond_again.log"; exit 1; }
cmp -s "$work/exp_cond/lfq_maxlfq.parquet" "$work/lfq_cond_again.parquet" \
    || { echo "quant-lfq --condition differs from the experiment's LFQ under condition"; exit 1; }
"$PY" - "$work/exp_cond/c/peptide_quant.parquet" "$work/pq_c_x2.parquet" <<'PYEOF'
import sys
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
t = pq.read_table(sys.argv[1])
i = t.schema.get_field_index("quantity")
t = t.set_column(i, "quantity", pc.multiply(t.column("quantity"), pa.scalar(2.0)))
pq.write_table(t, sys.argv[2], compression="snappy")
PYEOF
for arm in all condition none; do
    extra=()
    norm=median_ratio
    case "$arm" in
        condition) extra=(--condition A --condition A --condition B) ;;
        none) norm=none ;;
    esac
    "$BIN" quant-lfq --inputs "$work/exp_cond/a/peptide_quant.parquet" \
        "$work/exp_cond/b/peptide_quant.parquet" "$work/pq_c_x2.parquet" \
        --normalize "$norm" ${extra[@]+"${extra[@]}"} \
        --size-factors-out "$work/sf_$arm.tsv" --out "$work/lfq_$arm.parquet" \
        > "$work/lfq_$arm.log" 2>&1 || { tail -20 "$work/lfq_$arm.log"; exit 1; }
done
"$PY" - "$work" <<'PYEOF'
import csv, json, math, statistics, sys
import pyarrow.parquet as pq
w = sys.argv[1]
def tsv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))
m = json.load(open(f"{w}/exp_cond/experiment_manifest.json"))
ref = json.load(open(f"{w}/exp3/experiment_manifest.json"))
e, re_ = m["experiment"], ref["experiment"]
assert e["conditions"] == {"a": "A", "b": "A", "c": "B"}, e.get("conditions")
assert e["lfq_normalisation"]["scope"] == "condition", e["lfq_normalisation"]
assert re_["lfq_normalisation"]["scope"] == "all" and "conditions" not in re_, re_["lfq_normalisation"]
assert m["config_hash"] != ref["config_hash"]
cfg = json.loads(m["config_json"])
assert cfg["experiment"]["conditions"] == {"a": "A", "b": "A", "c": "B"}, cfg["experiment"]
assert "conditions" not in json.loads(ref["config_json"]).get("experiment", {})
# Under `condition` the default stable-set step is left out and the rest of the quantification
# recipe kept (the per-run tables above are the default experiment's); the experiment manifest
# and every quant report record that, and the default experiment records nothing.
res = e.get("quant_recipe_resolved")
assert res and [(r["key"], r["value"], r["default"]) for r in res] == [
    ("normalisation", "off", "stable_set")], res
assert "quant_recipe_resolved" not in re_, re_.get("quant_recipe_resolved")
assert "cross_run_normalisation" not in e and "cross_run_normalisation" in re_
for run in "abc":
    rp = json.load(open(f"{w}/exp_cond/{run}/peptide_quant.parquet.report.json"))["params"]
    assert rp.get("recipe_resolved") == res, (run, rp.get("recipe_resolved"))
    assert rp["fragment_selection"] == "PatternFit" and rp.get("window_centre") == "Profile", rp
    rp3 = json.load(open(f"{w}/exp3/{run}/peptide_quant.parquet.report.json"))["params"]
    assert "recipe_resolved" not in rp3, run
rows = tsv(f"{w}/exp_cond/lfq_size_factors.tsv")
assert [(r["run"], r["condition"]) for r in rows] == [("a", "A"), ("b", "A"), ("c", "B")], rows
f = {r["run"]: float(r["size_factor"]) for r in rows}
assert f["c"] == 1.0 and int(rows[2]["n_features"]) == 0, rows
assert abs(math.log(f["a"]) + math.log(f["b"])) < 1e-9 and int(rows[0]["n_features"]) > 0, rows
rows3 = tsv(f"{w}/exp3/lfq_size_factors.tsv")
assert [(r["run"], r["condition"]) for r in rows3] == [("a", ""), ("b", ""), ("c", "")], rows3
# quant-lfq with run c at twice the quantity: per condition the 2x stays (c is alone in B),
# over all runs it is taken for loading, and `none` applies no factor.
def ratio(arm):
    t = pq.read_table(f"{w}/lfq_{arm}.parquet").to_pydict()
    by = {}
    for g, r, q in zip(t["protein_group"], t["run"], t["quantity"]):
        by.setdefault(g, {})[r] = q
    rs = [v[2] / v[0] for v in by.values() if v.get(0) and v.get(2)]
    return statistics.median(rs), len(rs)
for arm, want in (("condition", 2.0), ("all", 1.0), ("none", 2.0)):
    got, n = ratio(arm)
    assert n > 10 and abs(got - want) < 0.02, (arm, got, n)
sf = {arm: {r["run"]: float(r["size_factor"]) for r in tsv(f"{w}/sf_{arm}.tsv")}
      for arm in ("all", "condition", "none")}
assert sf["none"] == {"0": 1.0, "1": 1.0, "2": 1.0}, sf["none"]
assert sf["condition"]["2"] == 1.0 and abs(sf["all"]["2"] / sf["all"]["0"] - 2.0) < 0.02, sf
print(f"    ok: conditions {e['conditions']} in the manifest and the hash, factors {f}; "
      f"run c at 2x keeps 2x per condition and under none, 1x over all runs")
PYEOF

# 5c. The DeepLC branches of the orchestrators, with a stub worker.
#
#     CI has no DeepLC, so every choice `run_groups` and `run-experiment` make about WHICH
#     DeepLC call to make, and where its output goes, ran only on a developer machine:
#     `groups.rt_adaptation = once_per_run` writing each band under the name a later run's
#     `shared_bands` looks for, the bands keeping an experiment-level re-prediction without
#     calling the worker, a later run taking the first grouped run's band slices
#     (`experiment.rt_library_scope = per_run`, where every run adapts its own bands), the refusal
#     of a deferred library the calibration did not fully re-predict, and
#     `experiment.overlap_front_threads`. A regression there (a later run failing with
#     "shared bands do not match", or a calibration silently skipped) passed CI.
#
#     The stub stands in for `deeplc_finetune.py` under the same positional contract: it
#     copies each `lib_in` to its `lib_out` (so every retention time is the library's own),
#     writes the `<lib_out>.summary.json` the engine reads, and appends one JSON line per call
#     to `MUMDIA_STUB_DEEPLC_LOG`. A `deeplc-4.5.0.dist-info` on `PYTHONPATH` answers the
#     engine's version check. What is asserted is the calls and the files, not retention
#     times.
echo "=== smoke: DeepLC branch selection with a stub worker"
stub="$work/stub"
rm -rf "$stub"
mkdir -p "$stub"
# Written by Python, so the interpreter path and the directories land in the JSON in the
# form the engine and the interpreter both read on every platform.
stub_env=$("$PY" - "$stub" <<'PYEOF'
import json, os, sys
root = os.path.abspath(sys.argv[1])
site = os.path.join(root, "site", "deeplc-4.5.0.dist-info")
scripts = os.path.join(root, "scripts")
os.makedirs(site)
os.makedirs(scripts)
with open(os.path.join(site, "METADATA"), "w", encoding="utf-8") as fh:
    fh.write("Metadata-Version: 2.1\nName: deeplc\nVersion: 4.5.0\n")
STUB = r'''"""Stand-in for deeplc_finetune.py in ci/smoke.sh (arm 5c). No DeepLC, no torch."""
import json, os, shutil, sys
import pyarrow.parquet as pq

VALUED = {"--multihead", "--q-train", "--window-holdout-frac", "--threads",
          "--predict-threads", "--shards", "--projection-cache", "--bands", "--epochs",
          "--patience", "--batch", "--seed"}
pos, opts, argv, i = [], {}, sys.argv[1:], 0
while i < len(argv):
    a = argv[i]
    if a in VALUED:
        opts[a] = argv[i + 1]
        i += 2
    elif a.startswith("--"):
        opts[a] = True
        i += 1
    else:
        pos.append(a)
        i += 1
lib_in, seed, lib_out = pos[:3]
if "--bands" in opts:
    with open(opts["--bands"], encoding="utf-8") as fh:
        pairs = [line.split("\t") for line in fh.read().splitlines() if line]
else:
    pairs = [[lib_in, lib_out]]
mode = ("multihead" if "--multihead" in opts else
        "repredict" if "--no-finetune" in opts else "finetune")
with open(os.environ["MUMDIA_STUB_DEEPLC_LOG"], "a", encoding="utf-8") as fh:
    fh.write(json.dumps({"mode": mode, "bands": "--bands" in opts, "seed": seed,
                         "pairs": pairs,
                         "projection_cache": opts.get("--projection-cache"),
                         "projection_default": "--projection-cache-default" in opts}) + "\n")
if os.environ.get("MUMDIA_STUB_DEEPLC_FAIL"):
    sys.exit("stub DeepLC worker: failing as asked (MUMDIA_STUB_DEEPLC_FAIL)")
fail_on = os.environ.get("MUMDIA_STUB_DEEPLC_FAIL_ON_SEED")
if fail_on and fail_on in seed:
    sys.exit("stub DeepLC worker: failing on this seed as asked (MUMDIA_STUB_DEEPLC_FAIL_ON_SEED)")
retain = int(os.environ.get("MUMDIA_STUB_DEEPLC_RETAIN", "0"))
for src, dst in pairs:
    shutil.copyfile(src, dst)
    rows = pq.read_metadata(src).num_rows
    with open(dst + ".summary.json", "w", encoding="utf-8") as fh:
        json.dump({"rows": rows, "repredicted": rows - retain, "retained_imported": retain,
                   "retained_non_standard": retain, "retained_no_prediction": 0,
                   "model": "stub"}, fh)
'''
with open(os.path.join(scripts, "deeplc_finetune.py"), "w", encoding="utf-8") as fh:
    fh.write(STUB)
# Present so the script directory resolves as one holding workers; never called here.
with open(os.path.join(scripts, "deeplc_worker.py"), "w", encoding="utf-8") as fh:
    fh.write('import sys\nsys.exit("stub: deeplc_worker.py is not stubbed")\n')

base = {
    "features": {"set": "extended"},
    "extract": {"apex_count_window": 5, "apex_rt_prior_s": 120.0, "gate_min_score": 0.2},
    "predict_frag": {"deeplc_python": sys.executable, "sidecar_script_dir": scripts,
                     "allow_native_predictors": True},
}
def arm(name, **sections):
    cfg = json.loads(json.dumps(base))
    for key, value in sections.items():
        cfg.setdefault(key, {}).update(value)
    with open(os.path.join(root, name + ".json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2)
banded = {"window_groups": 2, "calibration": "global"}
arm("union", groups=dict(banded, rt_adaptation="once_per_run"),
    rt_im_train={"multihead_calibration": 2})
arm("keep", groups=dict(banded, rt_adaptation="once_per_run"),
    rt_im_train={"multihead_calibration": 0})
arm("perrun", groups=dict(banded, rt_adaptation="once_per_run"),
    rt_im_train={"multihead_calibration": 2}, experiment={"rt_library_scope": "per_run"})
arm("defer", groups=dict(banded, rt_adaptation="once_per_run"),
    rt_im_train={"multihead_calibration": 2},
    predict_frag={"rt_predictor": "deeplc", "defer_deeplc_to_multihead": True})
arm("seq", rt_im_train={"multihead_calibration": 2, "multihead_anchors": "seed"},
    experiment={"parallel_runs": 1, "overlap_front_threads": 0})
arm("overlap", rt_im_train={"multihead_calibration": 2, "multihead_anchors": "seed"},
    experiment={"overlap_front_threads": 1})
# Search-anchored multi-head: the overlap is asked for, and refused, because the first run's
# adaptation is then a whole bootstrap search.
arm("boot", rt_im_train={"multihead_calibration": 2, "multihead_anchors": "search"},
    experiment={"parallel_runs": 1, "overlap_front_threads": 1})
# `auto` (the default): the fixture's seed is far below multihead_search_below, so the first
# run takes the bootstrap, sequentially and overlapped (auto keeps the overlap and runs the
# bootstrap on the adaptation's threads); with a threshold of 0 it keeps the seed anchors.
arm("auto", rt_im_train={"multihead_calibration": 2},
    experiment={"parallel_runs": 1, "overlap_front_threads": 0})
arm("auto_overlap", rt_im_train={"multihead_calibration": 2},
    experiment={"overlap_front_threads": 1})
arm("auto_seed", rt_im_train={"multihead_calibration": 2, "multihead_search_below": 0},
    experiment={"parallel_runs": 1, "overlap_front_threads": 0})
# The automatic multi-head calibration on a seed short of anchors at every anchor_q_ladder
# rung: skipped, and the imported library searched on base-model retention times instead.
arm("skip", rt_im_train={"min_seed_for_calibration": 1000000})
# A first run short of seed anchors (a near-blank input): the first run that has them adapts
# the library for every run, sequentially and overlapped.
arm("short", rt_im_train={"multihead_calibration": 2, "multihead_anchors": "seed"},
    experiment={"parallel_runs": 1, "overlap_front_threads": 0})
arm("short_overlap", rt_im_train={"multihead_calibration": 2, "multihead_anchors": "seed"},
    experiment={"overlap_front_threads": 1})
# No trailing newline: on Windows it would arrive as CR LF, and $( ) strips the LF only.
sys.stdout.write(os.path.join(root, "site"))
PYEOF
)
stub_site="${stub_env%$'\r'}"
# One stub call log per arm; each command below runs with the stub on PYTHONPATH only.
# Every command given to it is a `run` or a `run-experiment`, and gets `--retain all`: the
# assertions below read the library copies with recalibrated retention times and the
# `rt_bootstrap/` tables, which the default tier removes.
stub_run() {
    local name="$1"; shift
    PYTHONPATH="$stub_site" MUMDIA_STUB_DEEPLC_LOG="$stub/$name.calls.jsonl" "$@" --retain all \
        > "$stub/$name.log" 2>&1
}
stub_experiment() {
    local name="$1" cfgname="$2"; shift 2
    stub_run "$name" "$BIN" run-experiment \
        --lib-precursors "$work/lib_prec.parquet" --lib-fragments "$work/lib_frag.parquet" \
        --mzml "$work/fixture.mzML" --mzml "$work/fixture_b.mzML" \
        --run-names a --run-names b --out-dir "$stub/$name" \
        --config "$stub/$cfgname.json" --threads 2 "$@"
}
for a in union keep perrun; do
    stub_experiment "$a" "$a" \
        || { tail -30 "$stub/$a.log"; echo "stub arm $a failed"; exit 1; }
done
# Under a cache root the multi-head call is given the default projection cache.
MUMDIA_CACHE_DIR="$stub/cache_root" stub_experiment seq seq \
    || { tail -30 "$stub/seq.log"; echo "stub arm seq failed"; exit 1; }
stub_experiment overlap overlap \
    || { tail -30 "$stub/overlap.log"; echo "stub arm overlap failed"; exit 1; }
# A failing adaptation under the overlap: the run fails, and with the worker's error.
if MUMDIA_STUB_DEEPLC_FAIL=1 stub_experiment overlap_fail overlap; then
    echo "the overlap arm succeeded although its DeepLC worker failed"; exit 1
fi
grep -q "DeepLC multi-head calibration failed" "$stub/overlap_fail.log" \
    || { tail -20 "$stub/overlap_fail.log"; echo "the overlap arm did not report the worker's failure"; exit 1; }
# `rt_im_train.multihead_anchors = search`: the adapting run is searched once on the
# seed-anchored library (rt_bootstrap/) and the calibration refitted on that search's
# confident targets; a failing refit keeps the seed-anchored library and the run finishes.
stub_experiment boot boot \
    || { tail -30 "$stub/boot.log"; echo "stub arm boot failed"; exit 1; }
stub_run boot_run "$BIN" run \
    --lib-precursors "$work/lib_prec.parquet" --lib-fragments "$work/lib_frag.parquet" \
    --mzml "$work/fixture.mzML" --out-dir "$stub/boot_run" --config "$stub/boot.json" \
    --threads 2 \
    || { tail -30 "$stub/boot_run.log"; echo "stub arm boot_run failed"; exit 1; }
MUMDIA_STUB_DEEPLC_FAIL_ON_SEED=search_anchors stub_run boot_fallback "$BIN" run \
    --lib-precursors "$work/lib_prec.parquet" --lib-fragments "$work/lib_frag.parquet" \
    --mzml "$work/fixture.mzML" --out-dir "$stub/boot_fallback" --config "$stub/boot.json" \
    --threads 2 \
    || { tail -30 "$stub/boot_fallback.log"; echo "a failing search-anchor refit failed the run"; exit 1; }
for a in boot boot_run; do
    grep -q "rt-bootstrap: refitting the multi-head calibration on" "$stub/$a.log" \
        || { echo "the $a arm did not log its search anchors"; exit 1; }
done
grep -q "the first run adapts the library alone" "$stub/boot.log" \
    || { echo "the boot arm did not refuse the overlap"; exit 1; }
grep -q "keeping the seed-anchored multi-head library" "$stub/boot_fallback.log" \
    || { tail -20 "$stub/boot_fallback.log"; echo "the fallback arm did not say it kept the seed library"; exit 1; }
# `multihead_anchors = auto`, the default: decided on the first run's seed anchors.
for a in auto auto_overlap auto_seed; do
    stub_experiment "$a" "$a" \
        || { tail -30 "$stub/$a.log"; echo "stub arm $a failed"; exit 1; }
done
for a in auto auto_overlap; do
    grep -q "multihead_anchors = auto chose search anchors" "$stub/$a.log" \
        || { tail -20 "$stub/$a.log"; echo "the $a arm did not choose search anchors"; exit 1; }
    grep -q "rt-bootstrap: refitting the multi-head calibration on" "$stub/$a.log" \
        || { echo "the $a arm did not refit on search anchors"; exit 1; }
done
grep -q "converting and seeding the other runs while the first adapts" "$stub/auto_overlap.log" \
    || { echo "the auto_overlap arm did not keep the overlap"; exit 1; }
grep -q "multihead_anchors = auto kept the seed anchors" "$stub/auto_seed.log" \
    || { tail -20 "$stub/auto_seed.log"; echo "the auto_seed arm did not keep the seed anchors"; exit 1; }
# A near-blank first run (one planted precursor, far below min_seed_for_calibration).
"$PY" ci/make_fixture_mzml.py \
    --precursors "$work/lib_prec.parquet" --fragments "$work/lib_frag.parquet" \
    --out "$work/blank.mzML" --n-planted 1 --windows 8 --quiet
for a in short short_overlap; do
    stub_run "$a" "$BIN" run-experiment \
        --lib-precursors "$work/lib_prec.parquet" --lib-fragments "$work/lib_frag.parquet" \
        --mzml "$work/blank.mzML" --mzml "$work/fixture.mzML" \
        --run-names a --run-names b --out-dir "$stub/$a" \
        --config "$stub/$a.json" --threads 2 \
        || { tail -30 "$stub/$a.log"; echo "stub arm $a failed"; exit 1; }
done
# The skipped multi-head calibration, in `run-experiment` and in `run`.
stub_experiment skip skip \
    || { tail -30 "$stub/skip.log"; echo "stub arm skip failed"; exit 1; }
stub_run skip_run "$BIN" run \
    --lib-precursors "$work/lib_prec.parquet" --lib-fragments "$work/lib_frag.parquet" \
    --mzml "$work/fixture.mzML" --out-dir "$stub/skip_run" --config "$stub/skip.json" \
    --threads 2 \
    || { tail -30 "$stub/skip_run.log"; echo "stub arm skip_run failed"; exit 1; }
# The deferred FASTA build: refused when the calibration keeps a row's placeholder iRT,
# accepted when it re-predicts every row.
stub_run defer_fast "$BIN" run --fasta test_data/fixture.fasta --mzml "$work/fixture.mzML" \
    --out-dir "$stub/defer_fast" --config "$stub/defer.json" --threads 2 \
    || { tail -30 "$stub/defer_fast.log"; echo "the deferred-DeepLC grouped run failed"; exit 1; }
grep -q "the deferred DeepLC pass was not needed" "$stub/defer_fast.log" \
    || { echo "the deferred-DeepLC run did not check its bands"; exit 1; }
if MUMDIA_STUB_DEEPLC_RETAIN=1 stub_run defer_kept "$BIN" run --fasta test_data/fixture.fasta \
        --mzml "$work/fixture.mzML" --out-dir "$stub/defer_kept" --config "$stub/defer.json" \
        --threads 2; then
    echo "a deferred-DeepLC run accepted bands that kept the placeholder iRT"; exit 1
fi
grep -q "kept the input iRT" "$stub/defer_kept.log" \
    || { tail -20 "$stub/defer_kept.log"; echo "the refusal did not say why"; exit 1; }
grep -q "reusing a previous run's adapted bands" "$stub/union.log" \
    || { echo "run b of the once_per_run arm did not reuse run a's bands"; exit 1; }
grep -q "the bands keep those values" "$stub/keep.log" \
    || { echo "the keep arm did not keep the experiment-level re-prediction"; exit 1; }
"$PY" - "$stub" "$work" <<'PYEOF'
import json, os, sys
from pathlib import Path
import pyarrow.parquet as pq

stub, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
def calls(name):
    path = stub / (name + ".calls.jsonl")
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]
def same(a, b):
    return Path(a).resolve() == Path(b).resolve()
def fail(msg):
    sys.exit("stub arms: " + msg)
bands = ("g00", "g01")

# once_per_run + multi-head: ONE worker call for run a's two bands, written under the names
# run b's shared_bands looks for; run b calls nothing and writes no band table.
c = calls("union")
if len(c) != 1 or c[0]["mode"] != "multihead" or not c[0]["bands"]:
    fail("union: expected one --bands multi-head call, got %r" % c)
want = [(stub / "union/a/groups" / g / "lib_precursors.parquet",
         stub / "union/a/groups" / g / "lib_precursors_multihead.parquet") for g in bands]
if [(Path(i).resolve(), Path(o).resolve()) for i, o in c[0]["pairs"]] != want:
    fail("union: band pairs %r, expected %r" % (c[0]["pairs"], want))
for g in bands:
    if not (stub / "union/a/groups" / g / "lib_precursors_multihead.parquet").exists():
        fail("union: run a wrote no adapted table for " + g)
    if list((stub / "union/b/groups" / g).glob("lib_precursors*.parquet")):
        fail("union: run b wrote a band table for %s although it reuses run a's" % g)

# once_per_run, multi-head off: the experiment re-predicts the library once and the bands
# keep it, so the worker runs once and no band table is written at all.
c = calls("keep")
if len(c) != 1 or c[0]["mode"] != "repredict" or c[0]["bands"]:
    fail("keep: expected one whole-library re-prediction, got %r" % c)
if not same(c[0]["pairs"][0][0], work / "lib_prec.parquet"):
    fail("keep: re-predicted %r, not the imported library" % c[0]["pairs"][0][0])
for run in ("a", "b"):
    for g in bands:
        if list((stub / "keep" / run / "groups" / g).glob("lib_precursors*.parquet")):
            fail("keep: %s/%s wrote a band table" % (run, g))

# once_per_run + multi-head under rt_library_scope = per_run: one --bands multi-head call
# per run, each over both bands, and run b takes run a's band slices instead of writing its
# own.
c = calls("perrun")
if [(x["mode"], x["bands"]) for x in c] != [("multihead", True)] * 2:
    fail("perrun: expected one --bands multi-head call per run, got %r" % c)
for k, run in enumerate(("a", "b")):
    if len(c[k]["pairs"]) != len(bands):
        fail("perrun: run %s adapted %d bands" % (run, len(c[k]["pairs"])))
    for (lib_in, lib_out), g in zip(c[k]["pairs"], bands):
        if not same(lib_in, stub / "perrun/a/groups" / g / "lib_precursors.parquet"):
            fail("perrun: run %s band %s read %r, not run a's slice" % (run, g, lib_in))
        if not same(lib_out,
                    stub / "perrun" / run / "groups" / g / "lib_precursors_multihead.parquet"):
            fail("perrun: run %s band %s wrote %r" % (run, g, lib_out))
for g in bands:
    if (stub / "perrun/b/groups" / g / "lib_precursors.parquet").exists():
        fail("perrun: run b wrote its own slice of " + g)

# The overlap: the same single multi-head call on run a, and the same scored table as the
# runs one after the other (the stub makes the adaptation a copy, so the fronts are the
# only thing the overlap could change).
for name in ("seq", "overlap"):
    c = calls(name)
    if len(c) != 1 or c[0]["mode"] != "multihead" or c[0]["bands"]:
        fail("%s: expected one multi-head call, got %r" % (name, c))
    if not same(c[0]["seed"], stub / name / "a/seed_psms.parquet"):
        fail("%s: calibrated against %r" % (name, c[0]["seed"]))
# The projection cache: the default directory under MUMDIA_CACHE_DIR, flagged as the
# default, and nothing at all where MUMDIA_CACHE_DIR=off leaves the default cache off.
c = calls("seq")[0]
if not c["projection_cache"] or not same(c["projection_cache"],
                                         stub / "cache_root" / "deeplc_projections"):
    fail("seq: the multi-head call got projection cache %r" % c["projection_cache"])
if not c["projection_default"]:
    fail("seq: the default projection cache was not flagged as the default")
for name in ("union", "keep", "perrun", "overlap"):
    for x in calls(name):
        if x["projection_cache"] is not None:
            fail("%s: a projection cache %r under MUMDIA_CACHE_DIR=off"
                 % (name, x["projection_cache"]))
a = pq.read_table(stub / "seq/scored_combined.parquet")
b = pq.read_table(stub / "overlap/scored_combined.parquet")
if not a.equals(b):
    fail("the overlapped experiment scored differently from the sequential one")
for run in ("a", "b"):
    if not (stub / "overlap" / run / "seed_psms.parquet").exists():
        fail("overlap: run %s has no seed table" % run)

# Search anchors: two multi-head calls on the adapting run, the first on the seed into
# rt_bootstrap/, the second on the bootstrap's anchors into the usual name, both over the
# base library; run b of the experiment reuses run a's library and calls nothing.
LIB = "fragment_library_precursors_multihead.parquet"
ANCHOR_COLUMNS = ["candidate_id", "peptidoform", "charge", "base_peptide_id", "label",
                  "score", "spectrum_q", "observed_rt"]
for name, out in (("boot", stub / "boot/a"), ("boot_run", stub / "boot_run"),
                  ("boot_fallback", stub / "boot_fallback")):
    c = calls(name)
    if len(c) != 2 or any(x["mode"] != "multihead" or x["bands"] for x in c):
        fail("%s: expected two single-table multi-head calls, got %r" % (name, c))
    if not same(c[0]["seed"], out / "seed_psms.parquet"):
        fail("%s: the first fit read %r, not the seed" % (name, c[0]["seed"]))
    if not same(c[0]["pairs"][0][1], out / "rt_bootstrap" / LIB):
        fail("%s: the seed-anchored fit wrote %r" % (name, c[0]["pairs"][0][1]))
    if not same(c[1]["seed"], out / "rt_bootstrap/search_anchors.parquet"):
        fail("%s: the refit read %r, not the search anchors" % (name, c[1]["seed"]))
    if not same(c[1]["pairs"][0][0], c[0]["pairs"][0][0]):
        fail("%s: the refit re-predicted %r, not the base library" % (name, c[1]["pairs"][0][0]))
    if not same(c[1]["pairs"][0][1], out / LIB):
        fail("%s: the refit wrote %r" % (name, c[1]["pairs"][0][1]))
    summary = json.loads((out / (LIB + ".summary.json")).read_text("utf-8"))
    a = pq.read_table(out / "rt_bootstrap/search_anchors.parquet")
    if a.column_names != ANCHOR_COLUMNS:
        fail("%s: anchor columns %r" % (name, a.column_names))
    if set(a.column("label").to_pylist()) != {"target"} or max(a.column("spectrum_q").to_pylist()) > 0.01:
        fail("%s: the anchors are not confident targets" % name)
    ids = a.column("candidate_id").to_pylist()
    if ids != sorted(set(ids)):
        fail("%s: the anchors are not one row per candidate in candidate order" % name)
    for f in ("psms_scored.parquet", "run_windows.parquet", "cal.json"):
        if not (out / "rt_bootstrap" / f).exists():
            fail("%s: the bootstrap pass left no %s" % (name, f))
    for f in ("chromatograms.parquet", "features.parquet", "psms_extracted.parquet"):
        if (out / "rt_bootstrap" / f).exists():
            fail("%s: the bootstrap pass kept its %s" % (name, f))
    if name == "boot_fallback":
        if summary.get("anchor_source") != "seed" or "search_anchors_fallback" not in summary:
            fail("boot_fallback: the summary does not record the fallback: %r" % summary)
        if (out / "rt_bootstrap" / LIB).exists():
            fail("boot_fallback: the seed-anchored library was not moved to the usual name")
    else:
        if summary.get("anchor_source") != "search" or summary["search_anchors"]["rows"] != a.num_rows:
            fail("%s: the summary does not record the search anchors: %r" % (name, summary))
for name in ("boot_run", "boot_fallback"):
    if not (stub / name / "peptides.tsv").exists():
        fail("%s: the run did not finish" % name)
m = json.loads((stub / "boot_run/manifest.json").read_text("utf-8"))
if "search-anchors" not in m["model_identities"]["rt_predictor"]:
    fail("boot_run: rt_predictor %r" % m["model_identities"]["rt_predictor"])
if m["artifacts"].get("rt_bootstrap_anchors", {}).get("schema_version") != 1:
    fail("boot_run: the manifest does not record the anchor table")
if not same(m["artifacts"]["fragment_library_precursors"]["path"], stub / "boot_run" / LIB):
    fail("boot_run: the manifest records %r as the library"
         % m["artifacts"]["fragment_library_precursors"]["path"])
m = json.loads((stub / "boot_fallback/manifest.json").read_text("utf-8"))
if "search-anchors" in m["model_identities"]["rt_predictor"] or "rt_bootstrap_anchors" in m["artifacts"]:
    fail("boot_fallback: the manifest claims a refit that did not happen")
if (stub / "boot/b/rt_bootstrap").exists() or list((stub / "boot/b").glob("fragment_library*")):
    fail("boot: run b adapted the library instead of reusing run a's")
if not (stub / "boot/scored_combined.parquet").exists():
    fail("boot: the experiment did not finish")

# `auto`: two multi-head calls on run a (seed, then search anchors) when the seed is short of
# anchors, one otherwise; the choice is recorded beside the library, the overlapped arm
# scores exactly as the sequential one, and run b reuses run a's library.
for name, chose in (("auto", "search"), ("auto_overlap", "search"), ("auto_seed", "seed")):
    c = calls(name)
    if len(c) != (2 if chose == "search" else 1):
        fail("%s: %d multi-head calls for a %s choice" % (name, len(c), chose))
    summary = json.loads((stub / name / "a" / (LIB + ".summary.json")).read_text("utf-8"))
    auto = summary.get("anchors_auto") or {}
    if auto.get("chose") != chose or summary.get("anchor_source") != chose:
        fail("%s: the summary records %r" % (name, summary))
    if auto.get("ion_mobility") is not False:
        fail("%s: a 3D run recorded ion_mobility %r" % (name, auto.get("ion_mobility")))
    if (stub / name / "b/rt_bootstrap").exists() or list((stub / name / "b").glob("fragment_library*")):
        fail("%s: run b adapted the library instead of reusing run a's" % name)
    m = json.loads((stub / name / "experiment_manifest.json").read_text("utf-8"))
    rt = m["model_identities"]["rt_predictor"]
    if ("search-anchors" in rt) != (chose == "search"):
        fail("%s: rt_predictor %r for a %s choice" % (name, rt, chose))
if auto["multihead_search_below"] != 0:
    fail("auto_seed: threshold %r" % auto["multihead_search_below"])
a = pq.read_table(stub / "auto/scored_combined.parquet")
b = pq.read_table(stub / "auto_overlap/scored_combined.parquet")
if not a.equals(b):
    fail("auto: the overlapped experiment scored differently from the sequential one")

# The skipped calibration: no multi-head call, and one base-model re-prediction of the
# imported library, beside the run under `run` and once for both runs under `run-experiment`.
for name in ("skip_run", "skip"):
    c = calls(name)
    if len(c) != 1 or c[0]["mode"] != "repredict" or c[0]["bands"]:
        fail("%s: expected one base-model re-prediction, got %r" % (name, c))
    if not same(c[0]["pairs"][0][0], work / "lib_prec.parquet"):
        fail("%s: re-predicted %r, not the imported library" % (name, c[0]["pairs"][0][0]))
    if not same(c[0]["pairs"][0][1], stub / name / "fragment_library_precursors_deeplc.parquet"):
        fail("%s: the re-prediction wrote %r" % (name, c[0]["pairs"][0][1]))
if not (stub / "skip/scored_combined.parquet").exists():
    fail("skip: the experiment did not finish")
m = json.loads((stub / "skip_run/manifest.json").read_text("utf-8"))
if not m["model_identities"]["rt_predictor"].endswith("-base"):
    fail("skip_run: rt_predictor %r for a skipped multi-head calibration"
         % m["model_identities"]["rt_predictor"])
if not same(m["artifacts"]["fragment_library_precursors"]["path"],
            stub / "skip_run/fragment_library_precursors_deeplc.parquet"):
    fail("skip_run: the manifest records %r as the library"
         % m["artifacts"]["fragment_library_precursors"]["path"])

# A short first run: one multi-head call, on run b's seed, and run a reads that library.
for name in ("short", "short_overlap"):
    c = calls(name)
    if len(c) != 1 or c[0]["mode"] != "multihead" or c[0]["bands"]:
        fail("%s: expected one multi-head call, got %r" % (name, c))
    if not same(c[0]["seed"], stub / name / "b/seed_psms.parquet"):
        fail("%s: calibrated against %r, not run b's seed" % (name, c[0]["seed"]))
    if list((stub / name / "a").glob("fragment_library*")):
        fail("%s: run a adapted a library of its own" % name)
    if not (stub / name / "scored_combined.parquet").exists():
        fail("%s: the experiment did not finish" % name)
a = pq.read_table(stub / "short/scored_combined.parquet")
b = pq.read_table(stub / "short_overlap/scored_combined.parquet")
if not a.equals(b):
    fail("short: the overlapped experiment scored differently from the sequential one")

# The deferred build: one --bands multi-head call per run, over the two bands.
for name in ("defer_fast", "defer_kept"):
    c = calls(name)
    if len(c) != 1 or c[0]["mode"] != "multihead" or len(c[0]["pairs"]) != 2:
        fail("%s: expected one two-band multi-head call, got %r" % (name, c))
print("    ok: once_per_run union, kept re-prediction, band slices reused per run, deferred "
      "library refused and accepted, overlap equal to sequential, search anchors refit and "
      "fall back, a skipped calibration re-predicted, a short first run adapted on the "
      "next (%d stub calls)"
      % sum(len(calls(n)) for n in ("union", "keep", "perrun", "seq", "overlap",
                                     "overlap_fail", "defer_fast", "defer_kept", "boot",
                                     "boot_run", "boot_fallback", "skip", "skip_run",
                                     "short", "short_overlap")))
PYEOF

# 5p. Protein annotations: the report of the run's scored table without the annotation table
#     (a copy of the scored table in a directory of its own), and with it (the scored table in
#     the run directory, which finds the table there). check_smoke.py asserts the first is the
#     run's TSVs with their three annotation cells empty, and a warning, and the second the
#     run's TSVs exactly.
echo "=== smoke: protein annotations"
mkdir -p "$work/report_plain"
cp "$work/out/psms_scored.parquet" "$work/report_plain/psms_scored.parquet"
for arm in plain annotated; do
    scored="$work/out/psms_scored.parquet"
    [ "$arm" = plain ] && scored="$work/report_plain/psms_scored.parquet"
    "$BIN" report --psms-scored "$scored" --out-dir "$work/report_$arm" --config "$cfg" \
        --peptide-quant "$work/out/peptide_quant.parquet" \
        --protein-quant "$work/out/protein_group_quant.parquet" > "$work/report_$arm.log" 2>&1 \
        || { tail -20 "$work/report_$arm.log"; echo "report ($arm) failed"; exit 1; }
done
"$BIN" report --psms-scored "$work/out/psms_scored.parquet" --out-dir "$work/report_q1" --q 1 \
    > "$work/report_q1.log" 2>&1 || { tail -20 "$work/report_q1.log"; echo "report (q 1) failed"; exit 1; }
[ ! -e "$work/report_plain/protein_annotations.parquet" ] \
    || { echo "the plain report arm has an annotation table"; exit 1; }

# 5p'. Protein annotations in the library itself (#299). The fixture library has the side table
#     `digest` wrote beside it; one copy gets those annotations written into its own
#     protein_ids / protein_names / genes columns (the rule `_lib_io.annotate_precursors`
#     applies for the importer and the decoy builders, a decoy taking its target's values,
#     here with pyarrow alone: the smoke needs no pandas) and no side table, another copy,
#     written by the same writer, has neither. check_smoke.py asserts that the first fills the
#     TSVs' cells from its columns, that the second runs, warns, records the gap in its
#     manifest and leaves the cells empty, and that the two score and quantify byte for byte
#     alike.
echo "=== smoke: protein annotations in the library"
mkdir -p "$work/lib_cols" "$work/lib_bare"
"$PY" - "$work/lib_prec.parquet" "$work/lib_cols/lib_precursors.parquet" \
    "$work/lib_bare/lib_precursors.parquet" <<'PYEOF'
import sys
sys.path.insert(0, "scripts")
import pyarrow as pa
import pyarrow.parquet as pq
from _lib_io import (ANNOTATION_COLUMNS, annotations_path, lookup_annotation,
                     read_protein_annotations)
src, cols, bare = sys.argv[1:4]
side = read_protein_annotations(annotations_path(src))
if not side:
    sys.exit(f"the fixture library should have its side table beside it, {annotations_path(src)}")
t = pq.read_table(src)
keys = [p[6:] if lab == "decoy" and p.startswith("DECOY_") else p
        for p, lab in zip(t.column("protein").to_pylist(), t.column("label").to_pylist())]
cells = [lookup_annotation(side, k) for k in keys]
annotated = t
for j, c in enumerate(ANNOTATION_COLUMNS):
    annotated = annotated.append_column(c, pa.array([x[j] for x in cells], pa.string()))
pq.write_table(annotated, cols, compression="snappy")
pq.write_table(t, bare, compression="snappy")
print(f"protein annotations: {len(side)} entries written into {cols}")
PYEOF
for arm in cols bare; do
    cp "$work/lib_frag.parquet" "$work/lib_$arm/lib_fragments.parquet"
    "$BIN" run --lib-precursors "$work/lib_$arm/lib_precursors.parquet" \
        --lib-fragments "$work/lib_$arm/lib_fragments.parquet" --mzml "$work/fixture.mzML" \
        --out-dir "$work/out_lib_$arm" --config "$cfg" --threads 2 > "$work/run_lib_$arm.log" 2>&1 \
        || { tail -20 "$work/run_lib_$arm.log"; echo "the library run ($arm) failed"; exit 1; }
done

# 6. Assertions.
echo "=== smoke: assertions"
#
# --min-assertions is the count cited in CHANGELOG.md and docs/19_getting_started.md.
# It said 112 in both while 117 actually ran, because nothing checked. It also
# catches a guard block that silently stopped executing, which fails no assertion
# and so reads as a pass.
"$PY" ci/check_smoke.py --out-dir "$work/out" --planted "$work/planted.json" \
    --compare-peptides "$work/out2/peptides.tsv" --experiment "$work/exp" \
    --experiment-named "$work/exp_named" --plain-report "$work/report_plain" \
    --annotated-report "$work/report_annotated" --loose-report "$work/report_q1" \
    --library-columns-run "$work/out_lib_cols" --library-bare-run "$work/out_lib_bare" \
    --min-assertions 218

echo "=== smoke: also check inspect and report run standalone"
"$BIN" inspect "$work/out/psms_scored.parquet" > /dev/null
"$BIN" report --psms-scored "$work/out/psms_scored.parquet" --out-dir "$work/report_only" \
    --peptide-quant "$work/out/peptide_quant.parquet" --q 0.05 > /dev/null
test -s "$work/report_only/peptides.tsv"
test -s "$work/report_only/precursors.tsv"

# Hashes of the user-facing outputs, for the cross-platform comparison in CI.
# Measured 2026-08-27: these are IDENTICAL on Windows and Linux, down to the
# quantity digits, so the native pipeline is byte-reproducible across operating
# systems and not merely across runs on one machine. That is a property worth
# keeping, and the only way to keep it is to check it.
#
# No expected value is committed. A golden hash would have to be updated by every
# legitimate change to scoring, which turns an improvement into a chore and
# eventually into a rubber stamp. CI compares the two platforms against each
# other instead.
hashfile="$repo/smoke_output_hashes.txt"
: > "$hashfile"
for f in peptides.tsv precursors.tsv proteins.tsv; do
    if command -v sha256sum >/dev/null 2>&1; then
        h=$(sha256sum "$work/out/$f" | cut -d" " -f1)
    else
        h=$(shasum -a 256 "$work/out/$f" | cut -d" " -f1)
    fi
    echo "$h  $f" >> "$hashfile"
done
echo "=== smoke: output hashes"
cat "$hashfile"

echo "SMOKE_OK"
