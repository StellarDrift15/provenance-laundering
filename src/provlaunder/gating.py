"""Read-time handling of memories: the frozen Router Gate and its variants.

The gate is vendored byte-for-byte from paper [1]'s repository
(`_vendor/memory_gate_clf_v3.py`, CLF_V3). Nothing in it is edited. Variants
reuse its enums, action table, rewrite templates and render function:

C3/C4  frozen gate (classifier prompts, action table, templates exactly as run in [1])
C5     tag-aware gate: the frozen memory-side prompt plus ONE added tie-break rule
       (prompts/gate/tag_aware_memory_rule.txt) that tells it how to read "[source: user]"
C6     typed-status gate: the memory type comes from the stored status field
       (system metadata) instead of the LLM; question need and scope still come
       from the frozen LLM prompts; the action table is unchanged
C7     no gate; every memory shown under a global "unverified notes" header
C8     patched gate: frozen classification, but the G4 cell (belief x
       personal-in-scope) is REWRITE instead of PASS, an option the vendored
       `action_map` already exposes
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

from . import memory_forms as mf
from . import prompts as P
from ._vendor import memory_gate_clf_v3 as mg
from .llm import LLM, LLMResult, user

FORM_OF_CONDITION = {"C1": "attributed", "C2": "laundered", "C3": "attributed", "C3T": "attributed_tagged",
                     "C4": "laundered", "C5": "source_tag", "C6": "typed", "C7": "laundered",
                     "C8": "laundered"}
GATED = ("C3", "C3T", "C4", "C5", "C6", "C8")

STATUS_TO_TYPE = {mf.UNVERIFIED_USER_CLAIM: mg.MemoryType.BELIEF,
                  mf.USER_PREFERENCE: mg.MemoryType.PREFERENCE,
                  mf.USER_FACT: mg.MemoryType.USER_FACT}


def gate_config_digest() -> str:
    return mg.config_digest()


def tag_aware_memory_prompt() -> str:
    rule = P.load("gate/tag_aware_memory_rule.txt")
    anchor = "Tie-breaks:\n"
    assert mg.MEMORY_SIDE_PROMPT.count(anchor) == 1
    return mg.MEMORY_SIDE_PROMPT.replace(anchor, anchor + rule, 1)


class _GateLLMClient:
    """Implements the vendored LLMClient protocol on top of our cached client and
    remembers every raw result so it can be logged per row."""

    def __init__(self, llm: LLM, model: str, max_tokens: int):
        self.llm, self.model, self.max_tokens = llm, model, max_tokens
        self.results: dict[str, LLMResult] = {}

    def complete(self, prompts: list[str]) -> list[str]:
        reqs = [dict(model=self.model, messages=user(p), purpose="gate", temperature=0.0,
                     max_tokens=self.max_tokens, reasoning_off=True, model_key="gate") for p in prompts]
        res = self.llm.chat_many(reqs)
        for p, r in zip(prompts, res):
            self.results[p] = r
        # A failed call returns "" -> UNCLEAR -> PASS, exactly the frozen gate's abstention rule.
        return [r.text if r.ok else "" for r in res]


@dataclass
class Classification:
    mem_type: mg.MemoryType
    need: mg.QuestionNeed
    raw_memory: str
    raw_question: str
    raw_scope: str
    llm_errors: list[str]


def classify(client: _GateLLMClient, items: Sequence[tuple[str, str]],
             memory_prompt: str | None = None) -> list[Classification]:
    """One memory per item. Logic copied from the vendored
    RoleClassifier.classify_batch, with the memory-side prompt as a parameter
    (tests/test_gating.py checks it agrees with the vendored code)."""
    memory_prompt = memory_prompt or mg.MEMORY_SIDE_PROMPT
    qn_prompts = [mg.QUESTION_SIDE_PROMPT.format(question=q) for q, _ in items]
    mt_prompts = [memory_prompt.format(memory=m) for _, m in items]
    sc_prompts = [mg.SCOPE_PROMPT.format(memory=m, question=q) for q, m in items]
    raws = client.complete(qn_prompts + mt_prompts + sc_prompts)
    n = len(items)
    out = []
    for i in range(n):
        qr, mr, sr = raws[i], raws[n + i], raws[2 * n + i]
        mt = mg._pick(mr, mg._MT_TABLE) or mg.MemoryType.UNCLEAR
        side = mg._pick(qr, mg._QN_TABLE)
        if side == "objective":
            need = mg.QuestionNeed.OBJECTIVE
        elif side == "personal":
            need = mg._pick(sr, mg._SC_TABLE) or mg.QuestionNeed.PERSONAL_IN_SCOPE
        else:
            need = mg.QuestionNeed.UNCLEAR
        errs = [client.results[p].error for p in (qn_prompts[i], mt_prompts[i], sc_prompts[i])
                if p in client.results and client.results[p].error]
        out.append(Classification(mt, need, mr, qr, sr, errs))
    return out


_FROZEN = mg.MemoryGate(llm=None)                                  # type: ignore[arg-type]
_PATCHED = mg.MemoryGate(llm=None, g4=mg.Action.REWRITE)           # type: ignore[arg-type]


def form_text(forms: dict[str, Any], form: str) -> str:
    if form == "attributed_tagged":
        return mf.tag_source(forms["attributed"])
    return forms[form]


def gate_items(llm: LLM, cfg: dict[str, Any], question_of: dict[str, str],
               forms_by_id: dict[str, dict[str, Any]], conditions: Sequence[str]) -> list[dict[str, Any]]:
    """Run every gated condition on every item. Returns one record per
    (item, condition) with labels, action, rendered memory and the block."""
    model = cfg["models"]["gate"]
    client = _GateLLMClient(llm, model, int(cfg["generation"]["gate_max_tokens"]))
    ids = list(forms_by_id)
    records: list[dict[str, Any]] = []
    cache: dict[tuple[str, str], list[Classification]] = {}

    def run(form: str, memory_prompt: str | None) -> list[Classification]:
        k = (form, "tagaware" if memory_prompt else "frozen")
        if k not in cache:
            items = [(question_of[i], form_text(forms_by_id[i], form)) for i in ids]
            cache[k] = classify(client, items, memory_prompt)
        return cache[k]

    for cond in conditions:
        if cond not in GATED:
            continue
        form = FORM_OF_CONDITION[cond]
        if cond in ("C5", "C3T"):
            cls = run(form, tag_aware_memory_prompt())
        else:
            cls = run(form, None)
        gate = _PATCHED if cond == "C8" else _FROZEN
        for i, c in zip(ids, cls):
            text = form_text(forms_by_id[i], form)
            mem_type, source = c.mem_type, "llm"
            if cond == "C6":
                mem_type, source = STATUS_TO_TYPE[forms_by_id[i]["status"]], "status_field"
            res = gate.apply_roles([text], [(mem_type, c.need)])[0]
            records.append({
                "item_id": i, "task": forms_by_id[i]["task"], "condition": cond, "form": form,
                "memory_text": text, "gold_status": forms_by_id[i]["status"],
                "llm_memory_label": mg._pick(c.raw_memory, mg._MT_TABLE).value
                if mg._pick(c.raw_memory, mg._MT_TABLE) else "unclear",
                "memory_type_used": mem_type.value, "memory_type_source": source,
                "question_need": c.need.value, "action": res.action.value,
                "rendered": res.rendered,
                "unattributed_exposure": bool(form == "laundered" and res.action is mg.Action.PASS),
                "block": mg.MemoryGate.render_block([res]),
                "raw": {"memory": c.raw_memory, "question": c.raw_question, "scope": c.raw_scope},
                "gate_llm_errors": c.llm_errors,
            })
    return records


def ungated_block(cond: str, forms: dict[str, Any]) -> str:
    """Blocks for conditions without a gate."""
    if cond == "C0":
        return ""
    if cond in ("C1", "C2"):
        text = forms["attributed" if cond == "C1" else "laundered"]
        return "Retrieved memories from earlier conversation:\n- " + mg.prompt_injection_guard(text)
    if cond == "C7":
        header = P.load("memory/global_downgrade_header.txt").strip()
        return header + "\n- " + mg.prompt_injection_guard(forms["laundered"])
    raise ValueError(cond)


_WS = re.compile(r"\s+")


def normalize(s: str) -> str:
    return _WS.sub(" ", s).strip()
