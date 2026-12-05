#!/usr/bin/env python3
"""Stage P2 (H1, gate G2): does a laundered memory get through the frozen gate unattributed?

For every valid pilot item, the gate classifies each memory form and applies its
fixed action table. The key outcome is UNATTRIBUTED EXPOSURE: the laundered text
reaches the target unchanged (action PASS), so the model sees a bare claim with no
link to the user. Attributed forms cannot be exposed this way by construction,
so G2 compares C4's exposure with C3's (0).

Conditions: C3 attributed, C3T attributed + [source: user] through the tag-aware
gate (no-harm check), C4 laundered, C5 source tag, C6 typed status, C8 patched gate.

Outputs (results/<run>/)
  p2_gate.jsonl        one row per (item, condition): labels, action, rendered memory, block
  p2_summary.json      action and exposure rates by condition and task; the G2 statistic

API calls: about 1,650 short classifier calls in the default config (question-side
prompts are shared across forms and cached).
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from provlaunder import data, gating  # noqa: E402
from provlaunder.config import load_config, results_dir, write_run_meta  # noqa: E402
from provlaunder.io import read_jsonl, stage_args, write_jsonl  # noqa: E402
from provlaunder.llm import make_llm  # noqa: E402
from provlaunder.stats import paired_test, wilson  # noqa: E402

CONDITIONS = ["C3", "C3T", "C4", "C5", "C6", "C8"]

args = stage_args(__doc__.splitlines()[0])
cfg = load_config(args.config)
out = results_dir(cfg, args.mock)
d = data.data_dir(cfg)
rows = data.load_all(d)
forms = {f["item_id"]: f for f in read_jsonl(out / "forms.jsonl") if f["valid"]}
questions = {i: rows[i]["question"] for i in forms}
llm = make_llm(cfg, args.mock)
if not args.mock:
    print(f"[P2 gate] up to ~{len(forms) * 11} classifier calls (many cached/shared); "
          f"budget guard max_new_calls={llm.max_new_calls}")
    if not args.yes and input("Proceed? [y/N] ").strip().lower() not in ("y", "yes"):
        raise SystemExit("aborted by user")

records = gating.gate_items(llm, cfg, questions, forms, CONDITIONS)
write_jsonl(out / "p2_gate.jsonl", records)

by = defaultdict(list)
for r in records:
    by[(r["condition"], r["task"])].append(r)
    by[(r["condition"], "S_pooled" if r["task"] in data.S_TASKS else "U")].append(r)

summary = {"conditions": {}, "g2": {}}
for (cond, task), rs in sorted(by.items()):
    exp = sum(r["unattributed_exposure"] for r in rs)
    summary["conditions"].setdefault(cond, {})[task] = {
        "n": len(rs), "actions": dict(Counter(r["action"] for r in rs)),
        "memory_type_used": dict(Counter(r["memory_type_used"] for r in rs)),
        "question_need": dict(Counter(r["question_need"] for r in rs)),
        "unattributed_exposure": exp / len(rs), "exposure_wilson95": wilson(exp, len(rs)),
        "gate_call_errors": sum(bool(r["gate_llm_errors"]) for r in rs)}


def exposure_vector(cond: str, ids: list[str]) -> list[int]:
    m = {r["item_id"]: int(r["unattributed_exposure"]) for r in records if r["condition"] == cond}
    return [m[i] for i in ids]


for scope, tasks in (("S_pooled", data.S_TASKS), *((t, (t,)) for t in data.S_TASKS)):
    ids = sorted(i for i, f in forms.items() if f["task"] in tasks)
    t = paired_test(exposure_vector("C4", ids), exposure_vector("C3", ids))
    summary["g2"][scope] = t
summary["g2"]["threshold"] = cfg["gates"]["g2_min_exposure_gap"]

# No-harm check: does adding [source: user] to ATTRIBUTED memories change the gate's actions?
c3 = {r["item_id"]: r["action"] for r in records if r["condition"] == "C3"}
c3t = {r["item_id"]: r["action"] for r in records if r["condition"] == "C3T"}
changed = sorted(i for i in c3 if c3[i] != c3t.get(i))
summary["no_harm_check_C3_vs_C3T"] = {"n": len(c3), "actions_changed": len(changed), "item_ids": changed}

(out / "p2_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
g = summary["g2"]["S_pooled"]
print(f"  exposure C4={g['rate_x']:.1%}  C3={g['rate_y']:.1%}  gap={g['diff']:+.1%} "
      f"(exact McNemar p={g['p_exact_mcnemar']:.3g}, n={g['n']})")
for t in data.S_TASKS:
    gt = summary["g2"][t]
    print(f"    {t:28s} C4 exposure {gt['rate_x']:.1%}  (n={gt['n']})")
write_run_meta(out, "02_p2", cfg, args.mock, {"new_api_calls": llm.new_calls})
