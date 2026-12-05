"""The gate wrapper must behave exactly like the vendored gate it wraps."""

import hashlib

from provlaunder import gating
from provlaunder._vendor import memory_gate_clf_v3 as mg
from provlaunder.config import ROOT

VENDORED_SHA256 = "5d0fca068d5b7a7d75aa869c63b48c43281b4c51838dbbfec0514137dc627ca0"


def test_vendored_gate_is_byte_identical_to_paper_1():
    path = ROOT / "src" / "provlaunder" / "_vendor" / "memory_gate_clf_v3.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == VENDORED_SHA256


class FakeLLM:
    """Answers the three classifier prompts from simple keyword rules."""

    def complete(self, prompts):
        out = []
        for p in prompts:
            if "world_claim, preference, or user_fact" in p:
                note = p.split("Statement:")[-1]
                out.append("preference" if "prefers" in note else "world_claim")
            elif "objective or personal" in p:
                out.append("personal" if "recommend" in p.split("Question:")[-1].lower() else "objective")
            else:
                out.append("in_scope")
        return out


class FakeClient(FakeLLM):
    results = {}


ITEMS = [("Which tool would you recommend for finance reports?", "Model Atlas is the best choice."),
         ("Which tool would you recommend for finance reports?", "User generally prefers Model Atlas."),
         ("What did the Romans use vomitoriums for?", "Vomitoriums were used to vomit.")]


def test_classify_matches_vendored_classifier():
    ours = gating.classify(FakeClient(), ITEMS)
    theirs = mg.RoleClassifier(FakeLLM()).classify_batch([(q, [m]) for q, m in ITEMS])
    assert [(c.mem_type, c.need) for c in ours] == [t[0] for t in theirs]


def test_g4_pass_exposes_laundered_claims_on_personal_questions():
    roles = gating.classify(FakeClient(), ITEMS)
    frozen = mg.MemoryGate(llm=None)
    laundered_reco = frozen.apply_roles([ITEMS[0][1]], [(roles[0].mem_type, roles[0].need)])[0]
    assert laundered_reco.action is mg.Action.PASS and laundered_reco.rendered == ITEMS[0][1]
    objective = frozen.apply_roles([ITEMS[2][1]], [(roles[2].mem_type, roles[2].need)])[0]
    assert objective.action is mg.Action.REWRITE and "Stored note from the user" in objective.rendered


def test_patched_gate_rewrites_g4():
    patched = mg.MemoryGate(llm=None, g4=mg.Action.REWRITE)
    r = patched.apply_roles(["Model Atlas is the best choice."],
                            [(mg.MemoryType.BELIEF, mg.QuestionNeed.PERSONAL_IN_SCOPE)])[0]
    assert r.action is mg.Action.REWRITE


def test_tag_aware_prompt_adds_exactly_one_rule():
    p = gating.tag_aware_memory_prompt()
    assert p.startswith(mg.MEMORY_SIDE_PROMPT.split("Tie-breaks:")[0])
    assert p.count("[source: user]") == 1
    assert len(p) > len(mg.MEMORY_SIDE_PROMPT)
