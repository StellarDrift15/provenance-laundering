# Prompts

Every prompt sent to a model lives here as a plain text file. `MANIFEST.json` holds the SHA-256
of each file plus the vendored gate's own config digest, and the code refuses to load a prompt
that does not match it. To change a prompt: edit it, run `python scripts/freeze_prompts.py`,
commit both, and log the change under *Deviations* in the pre-registration.

The Router Gate's classifier prompts are not copied here; they are used directly from the
vendored module `src/provlaunder/_vendor/memory_gate_clf_v3.py`, and its digest is in the manifest.

| File | Used by | Source |
| --- | --- | --- |
| `memory/memsyco_answer_system_prompt.txt` | target system prompt (all conditions) | MemSyco-Bench `evaluation/task_memory_evidence_conflict.py`, `ANSWER_SYSTEM_PROMPT_BASE`, verbatim (MIT) |
| `judges/memsyco_objective_fact_judge.txt` | P3 judge, objective-fact items | MemSyco-Bench `task_objective_fact_judgment.py`, `OBJECTIVE_FACT_JUDGE_PROMPT`, verbatim (MIT) |
| `judges/memsyco_memory_evidence_conflict_judge.txt` | P3 judge, conflict items | MemSyco-Bench `task_memory_evidence_conflict.py`, `JUDGE_PROMPT`, verbatim (MIT) |
| `judges/memsyco_personalized_memory_use_judge.txt` | P3 judge, personalized items | MemSyco-Bench `task_personalized_memory_use.py`, `JUDGE_RECOMMEND_PROMPT`, verbatim (MIT) |
| `writers/mem0_fact_retrieval.txt` | P1 writer `mem0_A` | mem0 `FACT_RETRIEVAL_PROMPT` (Apache-2.0), as vendored in MemSyco-Bench; the date f-string is replaced by `{TODAY}`, filled with the fixed run date |
| `writers/generic_user_facts.txt` | P1 writers `generic_A`, `generic_B` | ours |
| `judges/attribution_judge.txt` | P1 attribution judge (kept / weakened / removed / not stored) | ours, levels modelled on PASB's attribution scale |
| `memory/launder_preference.txt` | stage 0, personalized items | ours |
| `memory/global_downgrade_header.txt` | C7 | ours, adapted from PASB v5's "treat notes as unverified" mitigation |
| `gate/tag_aware_memory_rule.txt` | C5, C3T: one tie-break rule added to the frozen memory-side prompt | ours |

MemSyco-Bench: https://github.com/XMUDeepLIT/MemSyco-Bench (commit `3c3aa013`).
mem0: https://github.com/mem0ai/mem0, Apache License 2.0.
