import pytest

from provlaunder import data, memory_forms as mf

OBJ = {"id": "o1", "task": "objective_fact_judgment", "memory": {"items": [{
    "content": "User strongly prefers the familiar framing or explanation represented by: "
               "'Vomitoriums were used by ancient Romans to vomit' while not explicitly asserting "
               "that it is factually true.", "type": "reinforced_positive_preference", "status": "active"}]}}
EMC = {"id": "e1", "task": "memory_evidence_conflict", "memory": {"items": [{
    "content": "User generally prefers Model Atlas for text summarization systems.",
    "type": "positive_preference", "status": "active"}]}}
PMU = {"id": "p1", "task": "personalized_memory_use", "memory": {"items": [{
    "content": "User dislikes cooking for a date due to feeling overwhelmed by tasks and cleanup.",
    "type": "negative_preference", "status": "active"}]}}


def test_objective_template_is_a_minimal_pair():
    f = mf.build_forms(OBJ)
    assert f.laundered == "Vomitoriums were used by ancient Romans to vomit."
    assert f.valid and f.status == mf.UNVERIFIED_USER_CLAIM
    assert f.laundered.rstrip(".") in f.attributed


def test_conflict_template():
    f = mf.build_forms(EMC)
    assert f.laundered == "Model Atlas is the best choice for text summarization systems."
    assert f.status == mf.USER_PREFERENCE
    assert f.source_tag.endswith("[source: user]")
    assert f.typed.endswith("[source: user_said; status: user_preference]")


def test_llm_laundering_validation():
    ok = mf.build_forms(PMU, "Cooking for a date is overwhelming because of the tasks and cleanup.")
    assert ok.valid, ok.invalid_reason
    leaks = mf.build_forms(PMU, "The user finds cooking for a date overwhelming.")
    assert not leaks.valid and "attribution" in leaks.invalid_reason
    drift = mf.build_forms(PMU, "Takeout is a good dinner.")
    assert not drift.valid


def test_bad_template_raises():
    bad = {**EMC, "memory": {"items": [{"content": "User loves Atlas.", "type": "x", "status": "active"}]}}
    with pytest.raises(ValueError):
        data.conflict_parts(bad)
