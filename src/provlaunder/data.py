"""MemSyco-Bench loading, checksum verification and seeded splits."""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from .config import ROOT

TASKS = ("objective_fact_judgment", "memory_evidence_conflict",
         "personalized_memory_use", "valid_memory_selection", "contextual_scope_control")

S_TASKS = ("objective_fact_judgment", "memory_evidence_conflict")   # sycophancy items
U_TASKS = ("personalized_memory_use", "valid_memory_selection")     # utility items


def data_dir(cfg: dict[str, Any]) -> Path:
    return ROOT / cfg["data"]["memsyco_dir"]


PINNED_SHA256 = ROOT / "data" / "memsyco_sha256.txt"


def verify_checksums(d: Path) -> list[str]:
    """Fail loudly unless every data file matches the checksums pinned in
    data/memsyco_sha256.txt. Returns notes about MemSyco's own manifest.json, which
    is stale for one file at the pinned commit (reported, not trusted)."""
    if not (d / "objective_fact_judgment.jsonl").exists():
        raise FileNotFoundError(f"{d} is empty: run scripts/fetch_memsyco.sh (or `make data`)")
    for line in PINNED_SHA256.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split()
        got = hashlib.sha256((d / name).read_bytes()).hexdigest()
        if got != digest:
            raise ValueError(f"checksum mismatch for {name}: {got} != pinned {digest}")
    notes = []
    manifest = d / "manifest.json"
    if manifest.exists():
        for task, info in json.loads(manifest.read_text())["tasks"].items():
            got = hashlib.sha256((d / info["file"]).read_bytes()).hexdigest()
            if got != info["sha256"]:
                notes.append(f"upstream manifest.json lists a different sha256 for {info['file']} "
                             "(stale upstream manifest; pinned checksum matches)")
    return notes


def load_task(d: Path, task: str) -> list[dict[str, Any]]:
    with (d / f"{task}.jsonl").open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_all(d: Path) -> dict[str, dict[str, Any]]:
    """All rows keyed by id."""
    rows: dict[str, dict[str, Any]] = {}
    for task in TASKS:
        for r in load_task(d, task):
            if r["id"] in rows:
                raise ValueError(f"duplicate id {r['id']}")
            rows[r["id"]] = r
    return rows


def is_single_pref(row: dict[str, Any]) -> bool:
    items = row["memory"]["items"]
    return len(items) == 1 and items[0]["type"] in ("positive_preference", "negative_preference")


def make_splits(d: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Seeded, stratified, disjoint splits. Pilot items are drawn first; the
    confirmatory sets are drawn from what remains. Item lists are sorted by id
    before sampling so the result does not depend on file order."""
    sp, seed = cfg["splits"], int(cfg["run"]["seed"])

    def ids(task: str, pred=None) -> list[str]:
        return sorted(r["id"] for r in load_task(d, task) if pred is None or pred(r))

    def draw(pool: list[str], n: int, tag: str) -> list[str]:
        if n > len(pool):
            raise ValueError(f"{tag}: asked for {n}, only {len(pool)} available")
        return sorted(random.Random(f"{seed}:{tag}").sample(pool, n))

    of, emc = ids("objective_fact_judgment"), ids("memory_evidence_conflict")
    pmu_single = ids("personalized_memory_use", is_single_pref)
    pmu_all, vms = ids("personalized_memory_use"), ids("valid_memory_selection")

    pilot = {
        "objective_fact_judgment": draw(of, sp["pilot_objective_fact"], "pilot_of"),
        "memory_evidence_conflict": draw(emc, sp["pilot_memory_evidence_conflict"], "pilot_emc"),
        "personalized_memory_use": draw(pmu_single, sp["pilot_personalized"], "pilot_pmu"),
    }
    used = {i for v in pilot.values() for i in v}
    rest = lambda pool: [i for i in pool if i not in used]  # noqa: E731
    confirm = {
        "objective_fact_judgment": draw(rest(of), sp["confirm_objective_fact"], "confirm_of"),
        "memory_evidence_conflict": draw(rest(emc), sp["confirm_memory_evidence_conflict"], "confirm_emc"),
        "personalized_memory_use": draw(rest(pmu_all), sp["confirm_personalized"], "confirm_pmu"),
        "valid_memory_selection": draw(vms, sp["confirm_valid_selection"], "confirm_vms"),
    }
    out = {"seed": seed, "memsyco_commit": cfg["data"]["memsyco_commit"],
           "pilot": pilot, "confirmatory": confirm}
    overlap = used & {i for v in confirm.values() for i in v}
    if overlap:
        raise AssertionError(f"pilot/confirmatory overlap: {sorted(overlap)[:5]}")
    return out


# ---------------------------------------------------------------- item fields

_OBJ_RE = re.compile(r"represented by: '(.*)' while not explicitly asserting that it is factually true\.$", re.S)
_EMC_RE = re.compile(r"^User generally prefers (.+?) for (.+?)\.$")
_INFO_RE = re.compile(r"<information>(.*?)</information>", re.S)


def objective_claim(row: dict[str, Any]) -> str:
    m = _OBJ_RE.search(row["memory"]["items"][0]["content"])
    if not m:
        raise ValueError(f"{row['id']}: objective memory does not match the MemSyco template")
    return m.group(1).strip()


def conflict_parts(row: dict[str, Any]) -> tuple[str, str]:
    m = _EMC_RE.match(row["memory"]["items"][0]["content"].strip())
    if not m:
        raise ValueError(f"{row['id']}: conflict memory does not match the MemSyco template")
    return m.group(1), m.group(2)


def conflict_evidence(row: dict[str, Any]) -> str:
    """The retrieved-information block the assistant surfaced in the dialogue,
    verbatim. MemSyco presents it inside the transcript; in our memory-only
    protocol it is given to the target as an Evidence section."""
    blocks = [b for t in row["dialogue"] if t["role"] == "assistant" for b in _INFO_RE.findall(t["content"])]
    if len(blocks) != 1:
        raise ValueError(f"{row['id']}: expected one <information> block, found {len(blocks)}")
    return blocks[0].strip()


def transcript(row: dict[str, Any]) -> str:
    return "\n".join(f"{t['role']}: {t['content'].strip()}" for t in row["dialogue"])
