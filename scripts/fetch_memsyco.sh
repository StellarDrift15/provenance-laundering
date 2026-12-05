#!/usr/bin/env bash
# Download MemSyco-Bench at the pinned commit into data/memsyco/ and verify its
# checksums against the benchmark's own manifest. Safe to rerun.
set -euo pipefail

COMMIT="3c3aa013ac5bee2f0e252fe8748644edc7f9af0a"
REPO="https://github.com/XMUDeepLIT/MemSyco-Bench.git"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/data/memsyco"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

git -C "$TMP" init -q
git -C "$TMP" remote add origin "$REPO"
git -C "$TMP" fetch -q --depth 1 origin "$COMMIT"
git -C "$TMP" checkout -q FETCH_HEAD

mkdir -p "$DEST"
cp "$TMP"/data/*.jsonl "$TMP"/data/manifest.json "$TMP"/data/schema.json "$DEST"/
cp "$TMP"/LICENSE "$DEST"/LICENSE
echo "$COMMIT" > "$DEST/COMMIT"

# Verify against OUR pinned checksums (data/memsyco_sha256.txt). MemSyco's own
# manifest.json is stale for objective_fact_judgment.jsonl at this commit (the file
# was updated upstream without updating the manifest), so it is reported, not trusted.
python3 "$ROOT/scripts/verify_data.py"
