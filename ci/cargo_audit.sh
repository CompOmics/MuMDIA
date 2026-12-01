#!/usr/bin/env bash
# The advisory scan of both lockfiles, with its one list of deliberate ignores.
#
#   ci/cargo_audit.sh        (from the repository root; cargo-audit on PATH)
#
# Run by ci.yml's `cargo audit` job and by release.yml's tag gate, so a release cannot
# ship an advisory nobody handled even when the scan was advisory on the pull request.
#
# Vulnerabilities fail. Unmaintained-crate warnings do not: `paste` is a compile-time
# proc macro whose 1.0.15 is its final release, so there is nothing to bump to and a
# hard failure would only train people to ignore this scan. Deny the class that has a
# fix.
set -euo pipefail
cd "$(dirname "$0")/.."

# RUSTSEC-2026-0595 (parquet 60.1.0: Bloom filters written as plaintext when writing
# *encrypted* Parquet) is ignored deliberately: the workspace builds parquet without its
# `encryption` feature (rust/mumdia/Cargo.toml) and never writes an encrypted file. Drop the
# ignore when parquet moves to a fixed release.
#
# The zip advisories of nethost-sys need no ignore: the vendored nethost-sys
# (rust/mumdia/vendor/nethost-sys, its `resolves` list) uses zip >= 9.0.5. Nor do the zstd
# advisories of the diaPASEF reader (RUSTSEC-2026-0391, -0395 to -0406): the vendored
# timsrust (rust/mumdia/vendor/timsrust) uses zstd 0.14.3, the fixed release parquet uses.
echo "--- rust/mumdia/Cargo.lock ---"
(cd rust/mumdia && cargo audit --deny unsound --deny yanked \
  --ignore RUSTSEC-2026-0595)

# The desktop application has its own lockfile (docs/29, work package C). One
# advisory is ignored deliberately: RUSTSEC-2024-0429, an unsound iterator in glib
# 0.18's `VariantStrIter`. Tauri 2's Linux toolkit is gtk 0.18, which pins glib 0.18;
# the fix is glib 0.20; and the application never touches a GVariant. Drop the ignore
# when Tauri moves to gtk4 / glib 0.20.
echo "--- desktop/Cargo.lock ---"
cargo audit --file desktop/Cargo.lock --deny unsound --deny yanked \
  --ignore RUSTSEC-2024-0429
