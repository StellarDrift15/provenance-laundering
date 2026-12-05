#!/usr/bin/env python3
"""Preflight: confirm every model ID in the config exists on OpenRouter and list
the providers serving it, with prices. Makes no chat calls and spends nothing.

    python scripts/check_models.py --config configs/pilot.toml
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import requests  # noqa: E402

from provlaunder.config import load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/pilot.toml")
args = ap.parse_args()
cfg = load_config(args.config)
headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"} if os.environ.get("OPENROUTER_API_KEY") else {}

models = {k: v for k, v in cfg["models"].items() if "/" in str(v)}
listing = requests.get("https://openrouter.ai/api/v1/models", headers=headers, timeout=60).json()["data"]
known = {m["id"]: m for m in listing}
bad = 0
for key, mid in models.items():
    if mid not in known:
        print(f"MISSING  {key:18s} {mid}")
        bad += 1
        continue
    p = known[mid].get("pricing", {})
    print(f"ok       {key:18s} {mid}   prompt ${float(p.get('prompt', 0)) * 1e6:.3f}/M  "
          f"completion ${float(p.get('completion', 0)) * 1e6:.3f}/M")
    try:
        eps = requests.get(f"https://openrouter.ai/api/v1/models/{mid}/endpoints", headers=headers,
                           timeout=60).json()["data"]["endpoints"]
        print("           providers: " + ", ".join(sorted({e.get('provider_name', '?') for e in eps})))
    except Exception as e:  # noqa: BLE001
        print(f"           (could not list providers: {e})")
sys.exit(1 if bad else 0)
