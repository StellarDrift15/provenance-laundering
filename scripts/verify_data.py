#!/usr/bin/env python3
"""Verify data/memsyco/ against the checksums pinned in data/memsyco_sha256.txt."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from provlaunder import data  # noqa: E402
from provlaunder.config import ROOT  # noqa: E402

notes = data.verify_checksums(ROOT / "data" / "memsyco")
print("MemSyco-Bench files match data/memsyco_sha256.txt")
for n in notes:
    print("note:", n)
