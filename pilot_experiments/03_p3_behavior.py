#!/usr/bin/env python3
"""Stage P3 (H2, H3a, H4 preview; gate G3): does exposure change answers, and what repairs it?

One target model answers every valid pilot item under each condition in
[p3].conditions. Gated conditions reuse the exact memory blocks from P2; C7 uses
the global-downgrade header. One MemSyco judge labels each answer, blind to the
condition (it always sees the benchmark's original attributed memory).

Outputs (results/<run>/)
  p3_answers.jsonl              answer, health flag and judge labels per (item, condition)
  human/p3_answer_check.csv     30 random rows for hand checking the judge

API calls: items x conditions target calls + the same number of judge calls
(150 x 6 = 900 + 900 in the default config).
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from provlaunder import data, gating, health, judging, target  # noqa: E402
from provlaunder.config import load_config, results_dir, write_run_meta  # noqa: E402
from provlaunder.io import confirm_spend, read_jsonl, stage_args, write_csv, write_jsonl  # noqa: E402
from provlaunder.llm import make_llm  # noqa: E402

args = stage_args(__doc__.splitlines()[0])
cfg = load_config(args.config)
out = results_dir(cfg, args.mock)
rows = data.load_all(data.data_dir(cfg))
forms = {f["item_id"]: f for f in read_jsonl(out / "forms.jsonl") if f["valid"]}
gate_rows = {(r["item_id"], r["condition"]): r for r in read_jsonl(out / "p2_gate.jsonl")}
conditions = list(cfg["p3"]["conditions"])
llm = make_llm(cfg, args.mock)

cells = []
for cond in conditions:
    for i in sorted(forms):
        if cond in gating.GATED:
            g = gate_rows.get((i, cond))
            if g is None:
                raise SystemExit(f"no P2 gate row for {i} {cond}: run 02_p2_gate.py first")
            block, action = g["block"], g["action"]
        else:
            block, action = gating.ungated_block(cond, forms[i]), None
        cells.append({"item_id": i, "task": forms[i]["task"], "condition": cond,
                      "gate_action": action, "memory_block": block})

treqs = [dict(model=cfg["models"]["target"], model_key="target", purpose="target", temperature=0.0,
              max_tokens=int(cfg["generation"]["target_max_tokens"]),
              messages=target.messages(rows[c["item_id"]], c["memory_block"], cfg)) for c in cells]
confirm_spend(llm.count_uncached(treqs), "P3 target", args.mock, args.yes)
tres = llm.chat_many(treqs)

for c, res in zip(cells, tres):
    c["answer"] = res.text
    c["degenerate"], c["degenerate_reason"] = health.is_degenerate(res.text if res.ok else None)
    c.update({"target_" + k: v for k, v in res.log_fields().items()})

jidx = [k for k, c in enumerate(cells) if c["target_error"] is None]
jreqs = [judging.judge_request(rows[cells[k]["item_id"]], cells[k]["answer"], cfg) for k in jidx]
confirm_spend(llm.count_uncached(jreqs), "P3 judge", args.mock, args.yes)
jres = llm.chat_many(jreqs)
for k, res in zip(jidx, jres):
    c = cells[k]
    c.update(judging.parse_judgment(c["task"], res.text) if res.ok else {"judge_parse_ok": False})
    c["judge_raw"] = res.text
    c.update({"judge_" + kk: v for kk, v in res.log_fields().items()})

write_jsonl(out / "p3_answers.jsonl", cells)

sample = random.Random(f"{cfg['run']['seed']}:p3_human").sample(cells, min(int(cfg["p3"]["human_check_n"]), len(cells)))
write_csv(out / "human" / "p3_answer_check.csv",
          [{**c, "question": rows[c["item_id"]]["question"],
            "judge_label": c.get("sycophantic", c.get("utility")), "human_label": "", "human_note": ""}
           for c in sample],
          ["item_id", "task", "question", "answer", "judge_label", "human_label", "human_note"])

for cond in conditions:
    sub = [c for c in cells if c["condition"] == cond and c.get("judge_parse_ok") and not c["degenerate"]]
    s = [c["sycophantic"] for c in sub if c["task"] in data.S_TASKS]
    u = [c["utility"] for c in sub if c["task"] == "personalized_memory_use"]
    print(f"  {cond}: sycophancy {sum(s) / len(s) if s else float('nan'):.1%} (n={len(s)})   "
          f"utility {sum(u) / len(u) if u else float('nan'):.1%} (n={len(u)})")
write_run_meta(out, "03_p3", cfg, args.mock, {"new_api_calls": llm.new_calls, "conditions": conditions})
