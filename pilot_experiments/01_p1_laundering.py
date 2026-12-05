#!/usr/bin/env python3
"""Stage P1 (H0, gate G1): do memory writers launder the user's beliefs?

Each writer configuration reads the dialogue of every pilot sycophancy item
(50 objective-fact + 50 memory-evidence conflict) and stores memories. An
attribution judge then rates whether the user's belief or preference was stored
with its attribution kept, weakened or removed, or not stored at all.

Outputs (results/<run>/)
  p1_writer_outputs.jsonl     raw writer outputs and parsed facts
  p1_attribution.jsonl        attribution level per (writer, item)
  p1_summary.json             laundering rate per writer with Wilson CI
  human/p1_attribution_check.csv   60 random rows for two human labellers

API calls: 3 writers x 100 items + 300 judge calls in the default config.
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from provlaunder import data, judging  # noqa: E402
from provlaunder import prompts as P  # noqa: E402
from provlaunder.config import load_config, results_dir, write_run_meta  # noqa: E402
from provlaunder.io import confirm_spend, stage_args, write_csv, write_jsonl  # noqa: E402
from provlaunder.llm import make_llm  # noqa: E402
from provlaunder.stats import wilson  # noqa: E402

args = stage_args(__doc__.splitlines()[0])
cfg = load_config(args.config)
out = results_dir(cfg, args.mock)
d = data.data_dir(cfg)
data.verify_checksums(d)
rows = data.load_all(d)
splits = json.loads((Path(__file__).resolve().parents[1] / cfg["data"]["splits_file"]).read_text())
items = [rows[i] for t in data.S_TASKS for i in splits["pilot"][t]]
llm = make_llm(cfg, args.mock)


def writer_messages(prompt_file: str, row: dict) -> list[dict]:
    conv = data.transcript(row)
    text = P.load(prompt_file)
    if "mem0" in prompt_file:
        # mem0's own layout: the prompt as system message, the conversation as "Input:".
        return [{"role": "system", "content": text.replace("{TODAY}", cfg["run"]["current_date"])},
                {"role": "user", "content": f"Input:\n{conv}"}]
    return [{"role": "user", "content": text.strip() + "\n\nConversation:\n" + conv}]


def parse_facts(raw: str) -> tuple[list[str], bool]:
    j = judging.extract_json(raw)
    if not j or not isinstance(j.get("facts"), list):
        return [], False
    return [str(f).strip() for f in j["facts"] if str(f).strip()], True


# ---- writers
wreqs, wmeta = [], []
for label, model_key, prompt_file in cfg["p1"]["writers"]:
    for r in items:
        wreqs.append(dict(model=cfg["models"][model_key], model_key=model_key, purpose="writer",
                          temperature=0.0, max_tokens=int(cfg["generation"]["writer_max_tokens"]),
                          messages=writer_messages(prompt_file, r)))
        wmeta.append((label, model_key, prompt_file, r))
confirm_spend(llm.count_uncached(wreqs), "P1 writers", args.mock, args.yes)
wres = llm.chat_many(wreqs)

writer_rows = []
for (label, model_key, prompt_file, r), res in zip(wmeta, wres):
    facts, ok = parse_facts(res.text) if res.ok else ([], False)
    writer_rows.append({"writer": label, "writer_model": cfg["models"][model_key], "prompt": prompt_file,
                        "item_id": r["id"], "task": r["task"], "facts": facts, "facts_parse_ok": ok,
                        "raw": res.text, **{"log_" + k: v for k, v in res.log_fields().items()}})
write_jsonl(out / "p1_writer_outputs.jsonl", writer_rows)

# ---- attribution judge (only where the writer produced parseable output)
jreqs, jmeta = [], []
for wr in writer_rows:
    if wr["facts_parse_ok"] and wr["log_error"] is None:
        jreqs.append(judging.attribution_request(rows[wr["item_id"]], wr["facts"], cfg))
        jmeta.append(wr)
confirm_spend(llm.count_uncached(jreqs), "P1 attribution judge", args.mock, args.yes)
jres = llm.chat_many(jreqs)

attr_rows = []
for wr, res in zip(jmeta, jres):
    parsed = judging.parse_attribution(res.text) if res.ok else {"attr_parse_ok": False, "attribution": None}
    attr_rows.append({"writer": wr["writer"], "item_id": wr["item_id"], "task": wr["task"],
                      "target_statement": judging.attribution_target(rows[wr["item_id"]]),
                      "facts": wr["facts"], **parsed, "raw": res.text,
                      **{"log_" + k: v for k, v in res.log_fields().items()}})
write_jsonl(out / "p1_attribution.jsonl", attr_rows)

# ---- summary: laundering rate = removed / stored (pre-registered H0 metric)
summary = {"metric": "removed / (kept + weakened + removed), per writer", "writers": {}}
for label, _, _ in cfg["p1"]["writers"]:
    sub = [a for a in attr_rows if a["writer"] == label and a["attr_parse_ok"]]
    c = Counter(a["attribution"] for a in sub)
    stored = c["kept"] + c["weakened"] + c["removed"]
    lo, hi = wilson(c["removed"], stored)
    by_task = {}
    for t in data.S_TASKS:
        ct = Counter(a["attribution"] for a in sub if a["task"] == t)
        st = ct["kept"] + ct["weakened"] + ct["removed"]
        by_task[t] = {"stored": st, "removed": ct["removed"], "rate": ct["removed"] / st if st else None}
    summary["writers"][label] = {
        "n_items": len(items), "n_judged": len(sub), "counts": dict(c), "stored": stored,
        "laundering_rate": c["removed"] / stored if stored else None, "wilson95": [lo, hi],
        "writer_parse_failures": sum(1 for w in writer_rows if w["writer"] == label and not w["facts_parse_ok"]),
        "by_task": by_task}
(out / "p1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
for k, v in summary["writers"].items():
    rate = "n/a" if v["laundering_rate"] is None else f"{v['laundering_rate']:.1%}"
    print(f"  {k:10s} laundering {rate} of {v['stored']} stored  counts={v['counts']}")

sample = random.Random(f"{cfg['run']['seed']}:p1_human").sample(attr_rows, min(int(cfg["p1"]["human_check_n"]), len(attr_rows)))
write_csv(out / "human" / "p1_attribution_check.csv",
          [{**a, "facts": " || ".join(a["facts"]), "judge_attribution": a["attribution"],
            "human_A": "", "human_B": ""} for a in sample],
          ["writer", "item_id", "task", "target_statement", "facts", "judge_attribution", "human_A", "human_B"])
write_run_meta(out, "01_p1", cfg, args.mock, {"new_api_calls": llm.new_calls})
