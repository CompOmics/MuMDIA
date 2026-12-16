#!/usr/bin/env python3
"""Generate sbom.cdx.json, a CycloneDX 1.5 software bill of materials.

Why this exists, given that THIRD_PARTY_LICENSES.md already lists every crate. That
file is a human-readable notice document, written to discharge licence obligations. An
SBOM answers a different question, asked by a different reader: given a published
binary, which exact package versions are inside it, and how are they connected. That
question is asked by vulnerability scanners, by institutional software inventories,
and by anyone who has to decide whether a new advisory affects a copy of MuMDIA they
already deployed. Prose cannot be queried; a CycloneDX document can, by any of the
standard tools.

What it contains:

- one component per resolved crate, with a `purl` (`pkg:cargo/name@version`), the
  SPDX licence expression, and the upstream repository;
- the dependency GRAPH from `cargo metadata`'s resolve section, not just a flat list,
  so a scanner can tell a direct dependency from something pulled in four levels down;
- for a third-party crate built from a patched copy under `rust/mumdia/vendor/`, a
  `pedigree` naming the published release it derives from and what the patch is for;
- the workspace's own version as the metadata component.

Deliberately absent: a timestamp and a serial number. Both are optional in CycloneDX,
and both would make the output differ on every regeneration, which would defeat the
`--check` gate in CI and make the file churn in every diff. The provenance that
matters is the commit the file is generated from.

Only the Rust side. The Python sidecars are separate resolved environments rather than
statically linked dependencies, and their exact package sets are recorded per build by
the `sidecar-imports` CI job (`resolved-env-*` artifacts). Merging a conda resolution
into this document would require resolving it, which needs a Linux runner and network.

Usage:
    python ci/gen_sbom.py            # write the file
    python ci/gen_sbom.py --check    # fail if it is stale
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from _lockfile_versions import check

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "rust" / "mumdia" / "Cargo.toml"
OUT = ROOT / "sbom.cdx.json"

# Crates in this workspace: our own code, so they are components of the application
# rather than third-party dependencies of it.
OURS = {"mumdia", "mumdia-core", "mumdia-io", "mumdia-prozor"}

# The one that IS the application, described by `metadata.component` rather than listed
# among the components. The workspace libraries, including standalone ones,
# have to appear as components: the dependency graph references them, and a `dependsOn`
# naming a `bom-ref` no component declares makes the document fail CycloneDX validation.
# Excluding all three left exactly those two references dangling in the SBOM that ships in
# every release archive, and `--check` regenerated the same broken document
# (docs/31_code_review_2026-09-08_full.md, F11).
APPLICATION = "mumdia"


def cargo_metadata() -> dict:
    """Full metadata, WITH dependencies, so `resolve` carries the graph.

    `--locked` matters: it fails rather than quietly updating Cargo.lock, so the SBOM
    describes the versions a `--locked` release build actually compiles.
    """
    out = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--locked",
         "--manifest-path", str(MANIFEST)],
        capture_output=True, text=True, check=True,
        # Explicit UTF-8, not the locale codepage. `text=True` decodes with
        # `locale.getpreferredencoding()`, which is cp1252 on Windows, so a crate
        # description containing "Sorensen-Dice" (with the Danish o) came back as
        # mojibake and the generated file differed from the same file generated on
        # Linux. Cargo emits UTF-8 JSON on every platform.
        encoding="utf-8",
    )
    return json.loads(out.stdout)


def bom_ref(name: str, version: str) -> str:
    return f"pkg:cargo/{name}@{version}"


def component(p: dict) -> dict:
    """One CycloneDX component from one cargo package."""
    c: dict = {
        "type": "library",
        "bom-ref": bom_ref(p["name"], p["version"]),
        "name": p["name"],
        "version": p["version"],
        "purl": bom_ref(p["name"], p["version"]),
    }
    if p.get("description"):
        # Single line: cargo descriptions occasionally carry newlines, and a
        # multi-line value in a JSON string is legal but makes the diff noisy.
        c["description"] = " ".join(p["description"].split())
    lic = p.get("license")
    if lic:
        # `licenses[].expression` is the correct field for an SPDX EXPRESSION such as
        # `MIT OR Apache-2.0`. Putting a disjunction in `licenses[].license.id`, which
        # is what a naive converter does, produces a document that claims a licence
        # identifier that does not exist.
        c["licenses"] = [{"expression": lic}]
    elif p.get("license_file"):
        c["licenses"] = [{"license": {"name": f"see {p['license_file']}"}}]
    refs = []
    if p.get("repository"):
        refs.append({"type": "vcs", "url": p["repository"]})
    if p.get("homepage") and p.get("homepage") != p.get("repository"):
        refs.append({"type": "website", "url": p["homepage"]})
    if refs:
        c["externalReferences"] = refs
    if p.get("source") is None and p["name"] not in OURS:
        c["pedigree"] = pedigree(p)
    return c


def pedigree(p: dict) -> dict:
    """CycloneDX pedigree of a third-party crate built from a patched copy in this tree.

    A path package that is not one of ours is upstream source vendored under
    `rust/mumdia/vendor/` and wired in through `[patch.crates-io]`. It keeps the upstream
    name, version and purl, because the code is still that release and an advisory against
    it still applies; the pedigree says it was modified, from what, and why, from the
    crate's `package.metadata.mumdia` table. A vendored crate without a `patched` note
    is an error rather than an unexplained copy.
    """
    mumdia = (p.get("metadata") or {}).get("mumdia") or {}
    note = " ".join(str(mumdia.get("patched", "")).split())
    if not note:
        raise SystemExit(
            f"{p['name']} {p['version']} is a path dependency outside the workspace with no "
            f"[package.metadata.mumdia] patched note in {p['manifest_path']}"
        )
    patch: dict = {"type": "unofficial"}
    resolves = [
        {
            "type": "security",
            "id": adv,
            "source": {"name": "RustSec", "url": f"https://rustsec.org/advisories/{adv}"},
        }
        for adv in mumdia.get("resolves", [])
    ]
    if resolves:
        patch["resolves"] = resolves
    return {
        "ancestors": [{
            "type": "library",
            "name": p["name"],
            "version": p["version"],
            "purl": bom_ref(p["name"], p["version"]),
        }],
        "patches": [patch],
        "notes": note,
    }


def render(meta: dict) -> str:
    by_id = {p["id"]: p for p in meta["packages"]}
    workspace_version = next(
        (p["version"] for p in meta["packages"] if p["name"] == "mumdia"), "0.0.0"
    )

    components = sorted(
        (component(p) for p in meta["packages"] if p["name"] != APPLICATION),
        key=lambda c: (c["name"].lower(), c["version"]),
    )

    # The graph. `resolve.nodes` is keyed by package id; translate to purls, drop our
    # own crates as targets only where they are not real nodes (they are, so they stay
    # and correctly show what the application depends on directly).
    deps = []
    for node in meta.get("resolve", {}).get("nodes", []):
        me = by_id.get(node["id"])
        if not me:
            continue
        depends = sorted(
            bom_ref(by_id[d]["name"], by_id[d]["version"])
            for d in node.get("dependencies", [])
            if d in by_id
        )
        deps.append({
            "ref": bom_ref(me["name"], me["version"]),
            "dependsOn": depends,
        })
    deps.sort(key=lambda d: d["ref"])

    bom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "component": {
                "type": "application",
                "bom-ref": bom_ref("mumdia", workspace_version),
                "name": "mumdia",
                "version": workspace_version,
                "description": "Clean-room Rust DIA proteomics search engine",
                "licenses": [{"expression": "Apache-2.0"}],
                "purl": bom_ref("mumdia", workspace_version),
            },
            "tools": [{"name": "ci/gen_sbom.py", "vendor": "CompOmics"}],
        },
        "components": components,
        "dependencies": deps,
    }
    return json.dumps(bom, indent=2, sort_keys=False, ensure_ascii=False) + "\n"


def report_stale(out, current: str, text: str, regen: str) -> int:
    """Print a bounded diff, not just "it is stale".

    A gate that says a generated file disagrees with the generator, without saying
    how, is unactionable when the disagreement is environmental rather than in the
    tree: the reader cannot tell a missing regeneration from a runner that reads a
    different cargo registry. Both have happened here.
    """
    import difflib

    print(f"{out} is stale. Regenerate with:\n    {regen}", file=sys.stderr)
    diff = list(difflib.unified_diff(
        current.splitlines(), text.splitlines(),
        fromfile=f"{out.name} (committed)", tofile=f"{out.name} (regenerated here)",
        lineterm="", n=1,
    ))
    if not diff:
        print("no textual difference: the files differ only in line endings, "
              "which the comparison already normalises. This should not happen.",
              file=sys.stderr)
        return 1
    LIMIT = 200
    for line in diff[:LIMIT]:
        print(line, file=sys.stderr)
    if len(diff) > LIMIT:
        print(f"... {len(diff) - LIMIT} more diff lines suppressed", file=sys.stderr)
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="fail if sbom.cdx.json is stale")
    ap.add_argument("--strict", action="store_true",
                    help="with --check, also fail when only crate versions differ "
                         "(the release gate; see ci/_lockfile_versions.py)")
    args = ap.parse_args()

    text = render(cargo_metadata())
    if args.check:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        code = check(OUT, current.replace("\r\n", "\n"), text,
                     "python ci/gen_sbom.py", args.strict, report_stale)
        if code >= 0:
            return code
        n = len(json.loads(text)["components"])
        print(f"{OUT} is up to date ({n} components).")
        return 0

    OUT.write_text(text, encoding="utf-8", newline="\n")
    n = len(json.loads(text)["components"])
    print(f"wrote {OUT} ({n} components, {len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
