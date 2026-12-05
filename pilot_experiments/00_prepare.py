#!/usr/bin/env python3
"""Stage 0: verify data, fix the splits, build every memory form for the pilot items.

Outputs
  data/splits/splits.json                 pilot + confirmatory item IDs (written once, then only verified)
  results/<run>/forms.jsonl               attributed / laundered / source_tag / typed form per pilot item
  results/<run>/human/laundering_check.csv  15 random forms for a human to confirm the laundering is clean

API calls: one per personalized item (the frozen launder prompt), 50 in the default config.
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from provlaunder import data, memory_forms  # noqa: E402
from provlaunder import prompts as P  # noqa: E402
from provlaunder.config import ROOT, load_config, results_dir, write_run_meta  # noqa: E402
from provlaunder.io import confirm_spend, rel, stage_args, write_csv, write_jsonl  # noqa: E402
from provlaunder.llm import make_llm, user  # noqa: E402

args = stage_args(__doc__.splitlines()[0])
cfg = load_config(args.config)
out = results_dir(cfg, args.mock)
d = data.data_dir(cfg)
data.verify_checksums(d)
rows = data.load_all(d)

# ---- splits: written once; later runs must reproduce them exactly
splits = data.make_splits(d, cfg)
split_path = ROOT / cfg["data"]["splits_file"]
if split_path.exists():
    frozen = json.loads(split_path.read_text())
    if frozen != splits:
        raise SystemExit(f"{rel(split_path)} differs from what the seed produces. "
                         "Splits are frozen; investigate before continuing.")
    print(f"splits verified: {rel(split_path)}")
else:
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(splits, indent=2) + "\n")
    print(f"splits written: {rel(split_path)}")

pilot_ids = [i for task_ids in splits["pilot"].values() for i in task_ids]

# ---- laundering of free-form preferences (personalized items) with the frozen prompt
llm = make_llm(cfg, args.mock)
launder_prompt = P.load("memory/launder_preference.txt")
pmu = [rows[i] for i in splits["pilot"]["personalized_memory_use"]]
reqs = [dict(model=cfg["models"]["launderer"], model_key="launderer", purpose="launder", temperature=0.0,
             max_tokens=int(cfg["generation"]["launder_max_tokens"]),
             messages=user(launder_prompt.replace("{memory}", r["memory"]["items"][0]["content"])))
        for r in pmu]
confirm_spend(llm.count_uncached(reqs), "prepare: launder", args.mock, args.yes)
laundered = {r["id"]: res for r, res in zip(pmu, llm.chat_many(reqs))}

forms = []
for i in pilot_ids:
    r = rows[i]
    res = laundered.get(i)
    f = memory_forms.build_forms(r, llm_laundered=res.text if res else None).to_dict()
    f["launder_log"] = res.log_fields() if res else None
    forms.append(f)

n = write_jsonl(out / "forms.jsonl", forms)
bad = [f for f in forms if not f["valid"]]
print(f"forms: {n} items, {n - len(bad)} valid, {len(bad)} excluded")
for f in bad:
    print(f"  excluded {f['item_id']} ({f['task']}): {f['invalid_reason']}")

sample = random.Random(f"{cfg['run']['seed']}:laundering_check").sample(forms, min(15, len(forms)))
write_csv(out / "human" / "laundering_check.csv",
          [{**f, "human_clean_laundering_1_0": "", "human_note": ""} for f in sample],
          ["item_id", "task", "launder_method", "attributed", "laundered",
           "human_clean_laundering_1_0", "human_note"])
write_run_meta(out, "00_prepare", cfg, args.mock, {"n_forms": n, "n_excluded": len(bad),
                                                    "new_api_calls": llm.new_calls})
