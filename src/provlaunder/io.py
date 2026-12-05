"""Small helpers shared by the pilot scripts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable

from .config import ROOT


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run the earlier pilot stage first")
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def stage_args(description: str) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default="configs/pilot.toml", help="run configuration (TOML)")
    ap.add_argument("--mock", action="store_true",
                    help="no API calls: deterministic fake responses, written to results/<run>_mock/")
    ap.add_argument("--yes", action="store_true", help="skip the cost confirmation prompt")
    return ap.parse_args()


def confirm_spend(n_new: int, what: str, mock: bool, yes: bool) -> None:
    if mock or n_new == 0:
        print(f"[{what}] {n_new} uncached calls{' (mock)' if mock else ''}")
        return
    print(f"[{what}] about to make {n_new} uncached OpenRouter calls.")
    if not yes:
        ans = input("Proceed? [y/N] ").strip().lower()
        if ans not in ("y", "yes"):
            raise SystemExit("aborted by user")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)
