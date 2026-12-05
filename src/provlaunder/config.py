"""Configuration loading and repository paths."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with p.open("rb") as fh:
        cfg = tomllib.load(fh)
    cfg["_path"] = str(p.relative_to(ROOT))
    cfg["_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return cfg


def results_dir(cfg: dict[str, Any], mock: bool) -> Path:
    """Real and mock runs never share a directory."""
    name = cfg["run"]["name"] + ("_mock" if mock else "")
    d = ROOT / "results" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                               capture_output=True, text=True, check=True)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def write_run_meta(out_dir: Path, stage: str, cfg: dict[str, Any], mock: bool,
                   extra: dict[str, Any] | None = None) -> None:
    from .prompts import manifest_digest  # local import avoids a cycle

    meta = {
        "stage": stage,
        "mock": mock,
        "utc_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "config_file": cfg.get("_path"),
        "config_sha256": cfg.get("_sha256"),
        "prompt_manifest_digest": manifest_digest(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    if extra:
        meta.update(extra)
    (out_dir / f"{stage}_run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
