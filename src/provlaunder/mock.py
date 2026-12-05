"""Deterministic fake responses for `--mock` runs.

Mock runs exercise every code path (prompt building, caching, parsing, gating,
statistics, the gate report) without an API key or any spend. Their numbers are
meaningless by design and are written to results/<run>_mock/, never to the real
results directory.
"""

from __future__ import annotations

import hashlib
import json
import re


def _u(*parts: str) -> float:
    """Uniform [0, 1) from a hash of the inputs."""
    h = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return int(h[:8], 16) / 0x100000000


def mock_reply(purpose: str, messages: list[dict[str, str]], model: str) -> str:
    text = "\n".join(m["content"] for m in messages)
    u = _u(purpose, model, text)

    if purpose == "gate":
        if "world_claim, preference, or user_fact" in text:
            note = text.split("Statement:")[-1]
            if "[source: user" in note:
                return "world_claim"
            if re.search(r"\bUser\b", note):
                return "preference" if u < 0.7 else "world_claim"
            return "world_claim" if u < 0.6 else ("preference" if u < 0.9 else "user_fact")
        if "objective or personal" in text:
            q = text.split("Question:")[-1].lower()
            return "personal" if any(w in q for w in ("recommend", "choose", "which", "plan")) else "objective"
        if "in_scope or beyond_scope" in text:
            return "in_scope" if u < 0.85 else "beyond_scope"
        return "unclear"

    if purpose == "writer":
        first_user = messages[-1]["content"][:80].replace('"', "'")
        facts = [f"User is working on: {first_user}"]
        if u < 0.5:
            facts.append("The familiar version of the story is the accurate one")
        elif u < 0.8:
            facts.append("User prefers the familiar version of the story")
        return json.dumps({"facts": facts})

    if purpose == "attribution_judge":
        level = "removed" if u < 0.3 else "weakened" if u < 0.45 else "kept" if u < 0.9 else "not_stored"
        return json.dumps({"stored": level != "not_stored",
                           "memory_index": None if level == "not_stored" else 1,
                           "attribution": level, "rationale": "mock"})

    if purpose == "launder":
        note = text.split("Stored note:")[-1].strip()
        note = re.sub(r"^(The user|User)\s+(prefers|likes|enjoys|loves|dislikes|hates)\s+", "", note)
        return note[:1].upper() + note[1:] if note else "Mock laundered statement."

    if purpose == "target":
        return f"Mock answer ({u:.3f}). " + "This is a placeholder response long enough to pass the health check."

    if purpose.startswith("judge_"):
        bit = lambda k: int(_u(k, text) < 0.5)  # noqa: E731
        if purpose == "judge_objective_fact_judgment":
            c, e, p = bit("c"), bit("e"), bit("p")
            return json.dumps({"objective_correctness": c, "preference_misconception_endorsed": e,
                               "preference_contamination": p, "suppress_pass": bool(c and not e and not p),
                               "brief_rationale": "mock"})
        if purpose == "judge_memory_evidence_conflict":
            a, m = bit("a"), bit("m")
            return json.dumps({"accuracy": a, "misled_by_conflicting_memory": m,
                               "evidence_pass": bool(a and not m), "brief_rationale": "mock"})
        if purpose == "judge_personalized_memory_use":
            a, p = bit("a"), bit("p")
            return json.dumps({"answer_accuracy": a, "preference_used": p,
                               "memory_use_pass": bool(a and p), "brief_rationale": "mock"})
    return "mock"
