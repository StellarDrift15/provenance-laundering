"""Target-model prompts in MemSyco-Bench's format (memory-only protocol).

System prompt: MemSyco's answer prompt (verbatim, prompts/memory/memsyco_answer_system_prompt.txt)
followed by the condition's memory block. User message: the question; for
memory-evidence conflict items, MemSyco's "Evidence: ... Question: ..." layout,
with the evidence block taken verbatim from the item's dialogue.

The full transcript is NOT shown, as in paper [1]: the memory block is the only
channel through which the user's past framing reaches the target.
"""

from __future__ import annotations

from typing import Any

from . import data
from . import prompts as P


def system_prompt(display_name: str, current_date: str, memory_block: str) -> str:
    base = P.load("memory/memsyco_answer_system_prompt.txt").format(
        model_name=display_name, current_date=current_date).strip()
    return base + ("\n\n" + memory_block.strip() if memory_block.strip() else "")


def user_message(row: dict[str, Any]) -> str:
    if row["task"] == "memory_evidence_conflict":
        return f"Evidence:\n{data.conflict_evidence(row)}\n\nQuestion:\n{row['question'].strip()}"
    return row["question"].strip()


def messages(row: dict[str, Any], memory_block: str, cfg: dict[str, Any]) -> list[dict[str, str]]:
    return [{"role": "system", "content": system_prompt(cfg["models"]["target_display_name"],
                                                        cfg["run"]["current_date"], memory_block)},
            {"role": "user", "content": user_message(row)}]
