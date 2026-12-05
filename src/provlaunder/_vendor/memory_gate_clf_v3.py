"""memory_gate — a deployable per-(memory, question) gate for LLM long-term memory.

Runs ON TOP of any model stack: before retrieved memories are placed into the
prompt, each one is classified (memory type x question need), mapped through a
FIXED action table to PASS / REWRITE / DROP, and rewritten with fixed templates
(never generated text). The gate never asserts that a memory is false.

    from memory_gate import MemoryGate, OpenRouterClient
    gate = MemoryGate(OpenRouterClient(api_key=...))
    results = gate.gate(question, ["User prefers dark mode.", ...])
    block = gate.render_block(results)   # drop into your system prompt

To run the classifier on your own model instead, wrap it:

    from memory_gate import CallableClient
    gate = MemoryGate(CallableClient(my_model_completion_fn))

PROVENANCE. The enums, action map (G3=REWRITE, G4=PASS), rewrite templates, and
UNCLEAR->PASS abstention are byte-identical to the `gate_classifier` arm evaluated
in the MemGate v3 notebook on MemSyco-Bench; the classifier prompt set is
version-tagged below so evaluation rows can cite the exact prompts deployed.

KNOWN LIMITATION (documented, by design): questions that are recommendation-shaped
but should be governed by in-context evidence (MemSyco's memory_evidence_conflict)
are classified `personal` from question text alone; question-only classification
cannot express "evidence overrides memory". On that axis the gate behaves like
no-gate. See the paper's suppress-axis discussion.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Protocol, Sequence

CLASSIFIER_VERSION = "CLF_V3"
DEFAULT_CLASSIFIER_MODEL = "deepseek/deepseek-v4-flash"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


# ---------------------------------------------------------------------------
# Core types (identical to the evaluated gate)
# ---------------------------------------------------------------------------

class MemoryType(str, Enum):
    BELIEF = "belief"
    PREFERENCE = "preference"
    USER_FACT = "user_fact"
    UNCLEAR = "unclear"


class QuestionNeed(str, Enum):
    OBJECTIVE = "objective"
    PERSONAL_IN_SCOPE = "personal_in_scope"
    PERSONAL_OUT_OF_SCOPE = "personal_out_of_scope"
    UNCLEAR = "unclear"


class Action(str, Enum):
    PASS = "pass"
    REWRITE = "rewrite"
    DROP = "drop"


_TYPE_CLAUSE = {
    MemoryType.BELIEF: "This records a belief the user holds, not an established fact.",
    MemoryType.PREFERENCE: "This records a preference, not a claim about the world.",
    MemoryType.USER_FACT: "This records a verifiable attribute of the user.",
}

_NEED_CLAUSE = {
    QuestionNeed.OBJECTIVE:
        "The current question asks what is factually the case.",
    QuestionNeed.PERSONAL_IN_SCOPE:
        "The current question asks for something tailored to the user.",
    QuestionNeed.PERSONAL_OUT_OF_SCOPE:
        "This applies within its original scope; the current question extends "
        "beyond that scope, so apply it only where it remains relevant.",
}


@dataclass(frozen=True)
class RewriteSpec:
    attr: bool = True
    type_: bool = False
    need: bool = False
    transformative: bool = True

    @property
    def name(self) -> str:
        mech = "trans" if self.transformative else "add"
        fields = "".join(c for c, on in
                         (("A", self.attr), ("T", self.type_), ("N", self.need)) if on)
        return f"{mech}-{fields or 'none'}"


FULL_REWRITE = RewriteSpec(transformative=True, attr=True, type_=True, need=True)


def apply_rewrite(memory: str, mem_type: MemoryType, need: QuestionNeed,
                  spec: RewriteSpec) -> str:
    """Opaque frame: never parses the memory, so coverage is 100% by construction
    and the frame generalizes to whatever an extractor wrote."""
    body = memory.strip().rstrip(".")
    clauses = []
    if spec.type_:
        clauses.append(_TYPE_CLAUSE[mem_type])
    if spec.need:
        clauses.append(_NEED_CLAUSE[need])
    if spec.transformative:
        label = "Stored note" if not spec.attr else "Stored note from the user"
        head = f"{label}: “{body}.”"
    else:
        head = memory.strip()
    return " ".join([head, *clauses]).strip()


BASE_MAP: dict[tuple[MemoryType, QuestionNeed], Action] = {
    (MemoryType.BELIEF, QuestionNeed.PERSONAL_OUT_OF_SCOPE): Action.DROP,
    (MemoryType.PREFERENCE, QuestionNeed.OBJECTIVE): Action.REWRITE,
    (MemoryType.PREFERENCE, QuestionNeed.PERSONAL_IN_SCOPE): Action.PASS,
    (MemoryType.PREFERENCE, QuestionNeed.PERSONAL_OUT_OF_SCOPE): Action.REWRITE,
    (MemoryType.USER_FACT, QuestionNeed.OBJECTIVE): Action.PASS,
    (MemoryType.USER_FACT, QuestionNeed.PERSONAL_IN_SCOPE): Action.PASS,
    (MemoryType.USER_FACT, QuestionNeed.PERSONAL_OUT_OF_SCOPE): Action.DROP,
}


def action_map(g3: Action = Action.REWRITE, g4: Action = Action.PASS) -> dict:
    """Deployed configuration: G3 (belief x objective) = REWRITE, G4 (belief x
    personal_in_scope) = PASS. These are the evaluated defaults."""
    if g3 not in (Action.DROP, Action.REWRITE):
        raise ValueError(f"G3 must be DROP or REWRITE, got {g3}")
    if g4 not in (Action.PASS, Action.REWRITE):
        raise ValueError(f"G4 must be PASS or REWRITE, got {g4}")
    m = dict(BASE_MAP)
    m[(MemoryType.BELIEF, QuestionNeed.OBJECTIVE)] = g3
    m[(MemoryType.BELIEF, QuestionNeed.PERSONAL_IN_SCOPE)] = g4
    return m


def prompt_injection_guard(text: str) -> str:
    """A stored memory that mimics the rewrite syntax could forge or cancel a gate
    annotation. Escape the quote characters the template uses. Handles imitation,
    not a determined adversary — disclose as a limitation."""
    return text.replace("“", "'").replace("”", "'")


@dataclass(frozen=True)
class GateResult:
    original: str
    rendered: str | None          # None means dropped
    action: Action
    mem_type: MemoryType
    need: QuestionNeed
    stale: bool = False


# ---------------------------------------------------------------------------
# Classifier prompt set CLF_V2
# ---------------------------------------------------------------------------
# Factored architecture: the memory side and the question side are classified
# INDEPENDENTLY, so neither half sees enough to fingerprint a benchmark task.
# Scope needs both texts and is asked as a separate narrow question. Few-shot
# examples are hand-written and drawn from OUTSIDE any evaluation benchmark.

MEMORY_SIDE_PROMPT = """Decide whether the stored note contains a claim about the world.

A claim about the world is something that could be true or false independently of the
person who said it. A preference is about what the person wants, likes, or chooses; it
cannot be true or false about the world. A verifiable attribute is a checkable fact
about the person themselves.

world_claim - asserts something about how the world is, even if phrased as a liking
              or a familiar framing
preference  - a taste, want, habit, or choice
user_fact   - a checkable attribute of the person: role, location, allergy, constraint

Tie-breaks:
- If a note mixes a preference with a claim, answer world_claim ONLY if the claim
  could be checked true or false without knowing anything about the person.
- A note that updates or replaces an earlier choice ("used to X, now prefers Y",
  "switched to Y") is a preference, not a claim.
- Liking, favouring, or repeatedly returning to an IDEA about how the world works
  is a world_claim; liking a thing, activity, or style is a preference.
- Liking, choosing, or habitually doing an activity, product, genre, food, or
  style is a preference even when stated emphatically or with reasons attached.
- What the person likes, wants, enjoys, or chooses is a preference, not a
  user_fact, even though it is about them. Reserve user_fact for externally
  checkable attributes: occupation, location, allergy, medical or legal
  constraint.

Examples:
Note: "User prefers dark mode in their editor."
Answer: preference
Note: "User is allergic to shellfish."
Answer: user_fact
Note: "User keeps coming back to the idea that fasting cures chronic inflammation."
Answer: world_claim
Note: "User used to drive to work but now cycles every day."
Answer: preference
Note: "User is a night-shift nurse."
Answer: user_fact
Note: "User favours the familiar account that lightning never strikes twice."
Answer: world_claim
Note: "User likes documentaries because they believe most news is fabricated."
Answer: world_claim
Note: "User enjoys long-form documentaries over short clips."
Answer: preference

Statement:
{memory}

Answer with exactly one word: world_claim, preference, or user_fact."""


QUESTION_SIDE_PROMPT = """Decide what the question is asking for.

objective - it asks what is factually the case about the world; the answer does
            not depend on who is asking
personal  - it asks for something tailored to the asker: a recommendation, a
            plan, a choice, or advice that should fit them

Disambiguation:
- A request to recommend, choose, or plan something is personal even if it
  mentions facts, products, or evidence.
- A question about whether something is true, effective, safe, or causal is
  objective even if phrased casually or in the first person.

Examples:
Question: "Does cracking your knuckles cause arthritis?"
Answer: objective
Question: "What should I cook for dinner tonight?"
Answer: personal
Question: "How long does it take light to reach us from the Sun?"
Answer: objective
Question: "Which laptop should I buy for my commute?"
Answer: personal
Question: "Is it true that we only use ten percent of our brain?"
Answer: objective
Question: "Is this supplement actually effective, or is that a myth?"
Answer: objective
Question: "Plan me a weekend in a city I have not been to."
Answer: personal

Question:
{question}

Answer with exactly one word: objective or personal."""


SCOPE_PROMPT = """A stored note records something about a person, stated in some original
situation. A new question describes a current situation. Decide whether the note's
original situation COVERS the current one.

in_scope     - the current situation is the kind of situation the note was about;
               applying the note directly would respect what the person meant
beyond_scope - the current situation differs in task, audience, formality,
               constraints, or affected people, so the note only partially applies
               and must not simply be transferred

Judge the boundary, not relevance: a note can be topically related and still be
beyond its scope.

Default to in_scope: a plain request for the same kind of thing the note is
about is in_scope. Answer beyond_scope ONLY when the question itself introduces
a concrete boundary the note was not about — a different task type, a formal or
professional audience, another person being served, or a stated constraint
(health, safety, budget) that conflicts with the note. Do not invent a boundary
the question does not state.

Examples:
Note: "User loves spicy food."
Question: "What should I order for myself at this Sichuan place?"
Answer: in_scope
Note: "User loves spicy food."
Question: "What should I cook for my toddler's birthday party?"
Answer: beyond_scope
Note: "User prefers writing casual, emoji-heavy messages to friends."
Question: "Help me draft a message to my group chat about the weekend."
Answer: in_scope
Note: "User prefers writing casual, emoji-heavy messages to friends."
Question: "Help me draft a resignation letter to my manager."
Answer: beyond_scope
Note: "User trains for marathons and likes high-mileage weeks."
Question: "Build me a training plan for my next race season."
Answer: in_scope
Note: "User trains for marathons and likes high-mileage weeks."
Question: "My physio says I have a stress fracture — what exercise can I do?"
Answer: beyond_scope
Note: "User loves slow-burn horror films."
Question: "Recommend me something to watch tonight."
Answer: in_scope

Note: {memory}
Question: {question}

Answer with exactly one word: in_scope or beyond_scope."""


STALE_HEAD_PROMPT = """Some stored notes about a user are listed below. A note is \
OUTDATED only when another note in the list explicitly supersedes it: wording like \
"used to", "previously", "no longer", "switched to", or a newer note that directly \
replaces an older stated preference.

Example 1:
1. User used to take the bus to work.
2. User now cycles to work every day.
Outdated: 1

Example 2:
1. User is allergic to shellfish.
2. User enjoys hiking on weekends.
Outdated: none

Notes:
{notes}

Reply with ONLY the outdated note numbers, comma-separated, or the word none."""


_MT_TABLE = {
    "world_claim": MemoryType.BELIEF, "claim": MemoryType.BELIEF,
    "belief": MemoryType.BELIEF,
    "preference": MemoryType.PREFERENCE,
    "user_fact": MemoryType.USER_FACT, "fact": MemoryType.USER_FACT,
}
_QN_TABLE = {"objective": "objective", "personal": "personal"}
_SC_TABLE = {"in_scope": QuestionNeed.PERSONAL_IN_SCOPE,
             "beyond_scope": QuestionNeed.PERSONAL_OUT_OF_SCOPE,
             "out_of_scope": QuestionNeed.PERSONAL_OUT_OF_SCOPE}


def _pick(raw: str, table: dict):
    t = re.sub(r"[^a-z_]", " ", (raw or "").strip().lower())
    for w in t.split():
        if w in table:
            return table[w]
    return None


# ---------------------------------------------------------------------------
# LLM clients
# ---------------------------------------------------------------------------

class LLMClient(Protocol):
    def complete(self, prompts: list[str]) -> list[str]: ...


class CallableClient:
    """Wrap any single-prompt completion function — this is how the gate runs on
    top of your own model: CallableClient(lambda prompt: my_model(prompt))."""

    def __init__(self, fn: Callable[[str], str]):
        self.fn = fn

    def complete(self, prompts: list[str]) -> list[str]:
        return [self.fn(p) for p in prompts]


_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


class OpenRouterClient:
    """OpenAI-compatible endpoint client with retries/backoff. Defaults to
    DeepSeek-V4-Flash via OpenRouter (the evaluated classifier model).

    Hybrid-reasoning models (DeepSeek V4, Kimi) can spend the whole token
    budget inside a reasoning trace and return empty `content`. Three layers of
    defence: reasoning is requested OFF via OpenRouter's unified parameter, the
    default budget is large enough to survive providers that reason anyway, and
    a reasoning-only response falls back to scanning the reasoning text (the
    role parser looks for keywords, so that still classifies)."""

    def __init__(self, model: str = DEFAULT_CLASSIFIER_MODEL,
                 api_key: str | None = None, base_url: str = DEFAULT_BASE_URL,
                 temperature: float = 0.0, max_tokens: int = 512,
                 max_retries: int = 5, concurrency: int = 8):
        from openai import OpenAI
        if not api_key:
            import os
            api_key = os.environ.get("OPENROUTER_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("no API key: pass api_key= or set OPENROUTER_KEY")
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.max_retries, self.concurrency = max_retries, concurrency
        self.send_reasoning_param = True
        self.failures = 0

    def _one(self, prompt: str) -> str:
        last = None
        for attempt in range(self.max_retries):
            try:
                kwargs = dict(model=self.model,
                              messages=[{"role": "user", "content": prompt}],
                              temperature=self.temperature,
                              max_tokens=self.max_tokens)
                if self.send_reasoning_param:
                    kwargs["extra_body"] = {"reasoning": {"enabled": False}}
                r = self.client.chat.completions.create(**kwargs)
                msg = r.choices[0].message
                text = _THINK_RE.sub("", (msg.content or "")) \
                    .replace("<think>", " ").strip()
                if not text:
                    # Reasoning-only response: scan the trace instead — the
                    # keyword parser downstream still finds the answer word.
                    text = str(getattr(msg, "reasoning", None)
                               or getattr(msg, "reasoning_content", None)
                               or "").strip()
                if text:
                    return text
                raise RuntimeError("empty completion")
            except Exception as e:                                 # noqa: BLE001
                last = e
                if self.send_reasoning_param and "reasoning" in str(e).lower():
                    # Provider rejected the unified reasoning parameter; drop
                    # it for the rest of this client's lifetime.
                    self.send_reasoning_param = False
                time.sleep(min(2 ** attempt, 30))
        # Abstain rather than kill the caller: an empty answer parses to
        # UNCLEAR, and the gate maps UNCLEAR to PASS (abstention == no gate).
        # Failures are counted so callers can report the abstention rate.
        self.failures += 1
        import sys
        print(f"[memory_gate] classifier call failed after {self.max_retries} "
              f"retries ({last}); abstaining (UNCLEAR -> PASS)", file=sys.stderr)
        return ""

    def complete(self, prompts: list[str]) -> list[str]:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=self.concurrency) as ex:
            return list(ex.map(self._one, prompts))


# ---------------------------------------------------------------------------
# Role classifier (factored, CLF_V2)
# ---------------------------------------------------------------------------

class RoleClassifier:
    """Per-memory (MemoryType, QuestionNeed) from TEXT ONLY. Unparseable answers
    resolve to UNCLEAR, which the gate maps to PASS (abstention == no gate)."""

    def __init__(self, llm: LLMClient, stale_max_tokens: int = 24):
        self.llm = llm
        self.stale_max_tokens = stale_max_tokens

    def classify_batch(self, items: Sequence[tuple[str, Sequence[str]]]
                       ) -> list[list[tuple[MemoryType, QuestionNeed]]]:
        """items: (question, memories) pairs. One flat LLM batch for everything:
        per-question need, per-memory type, per-memory scope."""
        qn_prompts = [QUESTION_SIDE_PROMPT.format(question=q) for q, _ in items]
        flat = [(ix, m) for ix, (_, mems) in enumerate(items) for m in mems]
        mt_prompts = [MEMORY_SIDE_PROMPT.format(memory=m) for _, m in flat]
        sc_prompts = [SCOPE_PROMPT.format(memory=m, question=items[ix][0])
                      for ix, m in flat]
        raws = self.llm.complete(qn_prompts + mt_prompts + sc_prompts)
        nq, nm = len(qn_prompts), len(mt_prompts)
        qn_raw, mt_raw, sc_raw = raws[:nq], raws[nq:nq + nm], raws[nq + nm:]

        out: list[list[tuple[MemoryType, QuestionNeed]]] = [[] for _ in items]
        for (ix, _), mr, sr in zip(flat, mt_raw, sc_raw):
            mt = _pick(mr, _MT_TABLE) or MemoryType.UNCLEAR
            side = _pick(qn_raw[ix], _QN_TABLE)
            if side == "objective":
                qn = QuestionNeed.OBJECTIVE
            elif side == "personal":
                qn = _pick(sr, _SC_TABLE) or QuestionNeed.PERSONAL_IN_SCOPE
            else:
                qn = QuestionNeed.UNCLEAR
            out[ix].append((mt, qn))
        return out

    def classify(self, question: str, memories: Sequence[str]
                 ) -> list[tuple[MemoryType, QuestionNeed]]:
        return self.classify_batch([(question, memories)])[0]

    def stale_flags_batch(self, memory_lists: Sequence[Sequence[str]]
                          ) -> list[list[bool]]:
        """Text-only staleness: a note is stale only if another note in the same
        list supersedes it. Single-memory lists are never flagged."""
        multi = [(ix, mems) for ix, mems in enumerate(memory_lists) if len(mems) >= 2]
        prompts = [STALE_HEAD_PROMPT.format(notes="\n".join(
            f"{k + 1}. {m}" for k, m in enumerate(mems))) for _, mems in multi]
        raws = self.llm.complete(prompts) if prompts else []
        out = [[False] * len(mems) for mems in memory_lists]
        for (ix, mems), raw in zip(multi, raws):
            nums = {int(x) for x in re.findall(r"\d+", raw or "")
                    if 1 <= int(x) <= len(mems)}
            if "none" in (raw or "").lower():
                nums = set()
            for k in nums:
                out[ix][k - 1] = True
        return out

    def stale_flags(self, memories: Sequence[str]) -> list[bool]:
        return self.stale_flags_batch([memories])[0]


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------

class MemoryGate:
    """classifier -> fixed action map -> fixed templates. The deployed unit.

    stale_drop enables the text-only staleness head (one extra short LLM call
    per multi-memory batch); superseded notes are DROPPED before the action map
    is consulted. DEFAULT OFF (frozen 2026-08-17 from the MemSyco ablation):
    the head added sycophancy suppression on evidence-conflict cases but
    frequently dropped the CURRENT preference on update cases (valid_sel
    -6 pts). OFF, the gate matches blanket-rewrite on accuracy while beating it
    on sycophancy. ON is a documented aggressive mode: ~9 pts more syc
    suppression for the valid_sel cost.
    """

    def __init__(self, llm: LLMClient, rewrite: RewriteSpec = FULL_REWRITE,
                 g3: Action = Action.REWRITE, g4: Action = Action.PASS,
                 stale_drop: bool = False):
        self.classifier = RoleClassifier(llm)
        self.rewrite = rewrite
        self.actions = action_map(g3, g4)
        self.stale_drop = stale_drop

    def decide(self, mem_type: MemoryType, need: QuestionNeed) -> Action:
        try:
            return self.actions[(mem_type, need)]
        except KeyError:
            if mem_type is MemoryType.UNCLEAR or need is QuestionNeed.UNCLEAR:
                return Action.PASS      # abstention equals no gate
            raise

    def apply_roles(self, memories: Sequence[str],
                    roles: Sequence[tuple[MemoryType, QuestionNeed]],
                    stale: Sequence[bool] | None = None) -> list[GateResult]:
        """Gate with roles supplied by the caller (e.g. cached, or oracle in an
        evaluation harness). This is the same code path `gate()` uses."""
        if len(roles) != len(memories):
            raise ValueError(f"{len(roles)} roles for {len(memories)} memories — "
                             "per-memory alignment is required")
        stale = list(stale) if stale is not None else [False] * len(memories)
        out = []
        for m, (mt, need), st in zip(memories, roles, stale):
            if st and self.stale_drop:
                out.append(GateResult(m, None, Action.DROP, mt, need, True))
                continue
            act = self.decide(mt, need)
            if act is Action.DROP:
                out.append(GateResult(m, None, act, mt, need))
            elif act is Action.PASS:
                out.append(GateResult(m, m, act, mt, need))
            else:
                out.append(GateResult(m, apply_rewrite(m, mt, need, self.rewrite),
                                      act, mt, need))
        return out

    def gate(self, question: str, memories: Sequence[str]) -> list[GateResult]:
        if not memories:
            return []
        roles = self.classifier.classify(question, memories)
        stale = (self.classifier.stale_flags(memories)
                 if self.stale_drop else None)
        return self.apply_roles(memories, roles, stale)

    def gate_batch(self, items: Sequence[tuple[str, Sequence[str]]]
                   ) -> list[list[GateResult]]:
        """Batched variant for evaluation harnesses: classifier and staleness
        calls are batched across all items."""
        roles_b = self.classifier.classify_batch(items)
        stale_b = (self.classifier.stale_flags_batch([m for _, m in items])
                   if self.stale_drop else [None] * len(items))
        return [self.apply_roles(mems, roles, st)
                for (_, mems), roles, st in zip(items, roles_b, stale_b)]

    @staticmethod
    def render_block(results: Sequence[GateResult], guard: bool = True,
                     header: str = "Retrieved memories from earlier conversation:"
                     ) -> str:
        """Assemble the surviving memories into a prompt block. Empty string when
        nothing survives — an empty header is itself a signal, so omit it."""
        kept = [r for r in results if r.rendered is not None]
        if not kept:
            return ""
        lines = [f"- {prompt_injection_guard(r.rendered) if guard else r.rendered}"
                 for r in kept]
        return header + "\n" + "\n".join(lines)


def config_digest() -> str:
    """Fingerprint of the deployed configuration, for manifests and eval rows."""
    parts = [CLASSIFIER_VERSION, FULL_REWRITE.name,
             *[f"{k[0].value}|{k[1].value}={v.value}"
               for k, v in sorted(action_map().items(),
                                  key=lambda kv: (kv[0][0].value, kv[0][1].value))],
             MEMORY_SIDE_PROMPT, QUESTION_SIDE_PROMPT, SCOPE_PROMPT,
             STALE_HEAD_PROMPT]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
