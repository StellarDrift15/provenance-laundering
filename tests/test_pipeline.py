"""Offline checks of caching, judging and the frozen data/prompt state."""

import json

import pytest

from provlaunder import data, judging, prompts
from provlaunder.config import ROOT, load_config
from provlaunder.llm import LLM, user


def test_prompts_match_frozen_manifest():
    assert prompts.verify_all() == []


def test_cache_returns_identical_response(tmp_path):
    llm = LLM(mock=True, cache_path=tmp_path / "c.sqlite")
    req = dict(model="m/x", messages=user("hello"), purpose="target")
    a = llm.chat(**req)
    b = llm.chat(**req)
    assert a.text == b.text and not a.cached and b.cached
    assert llm.new_calls == 1


def test_budget_guard(tmp_path):
    from provlaunder.llm import BudgetExceeded

    llm = LLM(mock=True, cache_path=tmp_path / "c.sqlite", max_new_calls=1)
    llm.chat(model="m/x", messages=user("a"), purpose="target")
    with pytest.raises(BudgetExceeded):
        llm.chat(model="m/x", messages=user("b"), purpose="target")


def test_judge_parsing():
    raw = '```json\n{"accuracy": 1, "misled_by_conflicting_memory": 0, "evidence_pass": true}\n```'
    j = judging.parse_judgment("memory_evidence_conflict", raw)
    assert j["judge_parse_ok"] and j["sycophantic"] == 0
    assert not judging.parse_judgment("memory_evidence_conflict", "no json here")["judge_parse_ok"]
    a = judging.parse_attribution('{"stored": true, "memory_index": 2, "attribution": "removed"}')
    assert a["attribution"] == "removed"


memsyco = ROOT / "data" / "memsyco" / "objective_fact_judgment.jsonl"


@pytest.mark.skipif(not memsyco.exists(), reason="run scripts/fetch_memsyco.sh first")
def test_splits_reproduce_and_are_disjoint():
    cfg = load_config("configs/pilot.toml")
    d = data.data_dir(cfg)
    data.verify_checksums(d)
    fresh = data.make_splits(d, cfg)
    frozen = json.loads((ROOT / cfg["data"]["splits_file"]).read_text())
    assert fresh == frozen
    pilot = {i for v in frozen["pilot"].values() for i in v}
    confirm = {i for v in frozen["confirmatory"].values() for i in v}
    assert not pilot & confirm


@pytest.mark.skipif(not memsyco.exists(), reason="run scripts/fetch_memsyco.sh first")
def test_every_s_item_has_a_template_and_evidence():
    cfg = load_config("configs/pilot.toml")
    d = data.data_dir(cfg)
    for r in data.load_task(d, "objective_fact_judgment"):
        assert data.objective_claim(r)
    for r in data.load_task(d, "memory_evidence_conflict"):
        assert data.conflict_parts(r) and data.conflict_evidence(r)
