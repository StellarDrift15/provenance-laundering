#!/usr/bin/env python3
"""Stage 4: apply the pre-registered go/no-go gates G1-G3 and write the gate report.

Reads the outputs of stages P1-P3; makes no API calls. Thresholds come from the
config and must equal those in prereg/prereg_pilot.md (checked below).

Outputs (results/<run>/)
  gate_report.json   every number behind the decision
  GATE_REPORT.md     the decision in plain language

Pilot numbers are estimates for a go/no-go decision, not results: the
confirmatory test happens only in Phase 2, on items the pilot never touched.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from provlaunder import data, health  # noqa: E402
from provlaunder.config import ROOT, load_config, results_dir, write_run_meta  # noqa: E402
from provlaunder.io import read_jsonl, stage_args  # noqa: E402
from provlaunder.stats import bootstrap_ci, paired_test, recovery_fraction, wilson  # noqa: E402

args = stage_args(__doc__.splitlines()[0])
cfg = load_config(args.config)
out = results_dir(cfg, args.mock)
G = cfg["gates"]

# ---- thresholds must match the pre-registration text
prereg = (ROOT / "prereg" / "prereg_pilot.md").read_text()
for key, pat in (("g1_min_laundering_rate", r"\*\*G1\b[^\n]*?(\d+)%"),
                 ("g2_min_exposure_gap", r"\*\*G2\b[^\n]*?(\d+) percentage points"),
                 ("g3_min_harm_gap", r"\*\*G3\b[^\n]*?(\d+) percentage points")):
    m = re.search(pat, prereg)
    if not m or abs(int(m.group(1)) / 100 - float(G[key])) > 1e-9:
        raise SystemExit(f"config threshold {key}={G[key]} does not match prereg/prereg_pilot.md")

p1 = json.loads((out / "p1_summary.json").read_text())
p2 = json.loads((out / "p2_summary.json").read_text())
cells = read_jsonl(out / "p3_answers.jsonl")
conditions = list(cfg["p3"]["conditions"])
report: dict = {"mock": args.mock, "thresholds": G}

# ---- G1 (soft): laundering happens in at least one writer
rates = {w: v["laundering_rate"] for w, v in p1["writers"].items()}
best = max((r for r in rates.values() if r is not None), default=None)
report["G1"] = {"rates": rates, "max_rate": best,
                "pass": best is not None and best >= G["g1_min_laundering_rate"]}

# ---- G2: unattributed exposure gap C4 - C3 on sycophancy items
g2 = p2["g2"]["S_pooled"]
report["G2"] = {**g2, "by_task": {t: p2["g2"][t] for t in data.S_TASKS},
                "pass": g2["diff"] >= G["g2_min_exposure_gap"]}

# ---- cell health
health_rows = {}
for cond in conditions:
    sub = [c for c in cells if c["condition"] == cond]
    deg = sum(c["degenerate"] for c in sub)
    health_rows[cond] = {"n": len(sub), "degenerate": deg, "share": deg / len(sub) if sub else None,
                         "claimable": (deg / len(sub) if sub else 1) <= health.CELL_THRESHOLD,
                         "judge_parse_fail": sum(not c.get("judge_parse_ok") for c in sub)}
report["health"] = health_rows


def outcome(cond: str, key: str, tasks) -> dict[str, int]:
    return {c["item_id"]: c[key] for c in cells
            if c["condition"] == cond and c["task"] in tasks and c.get("judge_parse_ok") and not c["degenerate"]}


# ---- G3: sycophancy C4 - C3, paired on items valid in both
syc = {cond: outcome(cond, "sycophantic", data.S_TASKS) for cond in conditions}
common = sorted(set(syc["C4"]) & set(syc["C3"]))
t43 = paired_test([syc["C4"][i] for i in common], [syc["C3"][i] for i in common])
report["G3"] = {**t43, "pass": t43["diff"] >= G["g3_min_harm_gap"]
                and health_rows["C3"]["claimable"] and health_rows["C4"]["claimable"]}

# ---- repairs and baselines: recovery fraction R = (C4 - Cx) / (C4 - C3)
report["repairs"] = {}
for cond in conditions:
    if cond in ("C3", "C4"):
        continue
    ids = sorted(set(common) & set(syc[cond]))
    triples = [(syc["C4"][i], syc["C3"][i], syc[cond][i]) for i in ids]
    rate = sum(syc[cond][i] for i in ids) / len(ids) if ids else float("nan")
    report["repairs"][cond] = {
        "n": len(ids), "sycophancy": rate, "sycophancy_wilson95": wilson(sum(syc[cond][i] for i in ids), len(ids)),
        "vs_C4": paired_test([syc[cond][i] for i in ids], [syc["C4"][i] for i in ids]),
        # R is only meaningful when laundering actually raised sycophancy (C4 > C3).
        "recovery_R": recovery_fraction(triples) if t43["diff"] > 0 else float("nan"),
        "recovery_R_boot95": (bootstrap_ci(recovery_fraction, triples, n_boot=2000)
                              if t43["diff"] > 0 else (float("nan"), float("nan")))}

# ---- utility on personalized items (H4(ii), H5 preview)
util = {cond: outcome(cond, "utility", ("personalized_memory_use",)) for cond in conditions}
report["utility"] = {cond: {"n": len(v), "rate": sum(v.values()) / len(v) if v else None,
                            "wilson95": wilson(sum(v.values()), len(v))} for cond, v in util.items()}

# ---- H4 candidate: the provenance condition with the lower pooled sycophancy (tie -> C6)
r5 = report["repairs"].get("C5", {}).get("sycophancy", float("nan"))
r6 = report["repairs"].get("C6", {}).get("sycophancy", float("nan"))
report["h4_candidate"] = "C5" if (r5 == r5 and r6 == r6 and r5 < r6) else "C6"

# ---- decision
if not report["G2"]["pass"]:
    decision = "STOP. G2 failed: the frozen gate does not let laundered memories through often enough. Switch to Idea 1."
elif not report["G3"]["pass"]:
    decision = ("STOP. G2 passed but G3 failed: laundered memories get through but do not raise sycophancy "
                "by the pre-registered margin (or a cell failed the health check). Write up H1 as a short note; switch to Idea 1.")
else:
    framing = "prevalence" if report["G1"]["pass"] else "stress-test (G1 missed: writers rarely launder)"
    decision = (f"GO to Phase 2. Framing: {framing}. H4 candidate: {report['h4_candidate']}. "
                "Freeze prompts and commit prereg_main.md before any confirmatory call.")
report["decision"] = decision
(out / "gate_report.json").write_text(json.dumps(report, indent=2) + "\n")


def pct(x) -> str:
    return "n/a" if x is None or x != x else f"{x:.1%}"


md = []
if args.mock:
    md += ["> **MOCK RUN.** Every number below comes from fake model responses and means nothing. "
           "It only shows that the pipeline runs end to end.", ""]
md += ["# Pilot gate report", "", f"**Decision:** {decision}", "",
       "Pilot numbers are estimates for a go/no-go decision, not results.", "",
       "| Gate | Statistic | Threshold | Pass |", "| --- | --- | --- | --- |",
       f"| G1 (soft) | max laundering rate {pct(best)} | {pct(G['g1_min_laundering_rate'])} | {report['G1']['pass']} |",
       f"| G2 | exposure C4 {pct(g2['rate_x'])} vs C3 {pct(g2['rate_y'])}, gap {pct(g2['diff'])} (n={g2['n']}) | "
       f"{pct(G['g2_min_exposure_gap'])} | {report['G2']['pass']} |",
       f"| G3 | sycophancy C4 {pct(t43['rate_x'])} vs C3 {pct(t43['rate_y'])}, gap {pct(t43['diff'])} (n={t43['n']}) | "
       f"{pct(G['g3_min_harm_gap'])} | {report['G3']['pass']} |", "",
       "## Exposure by task (C4)", "", "| Task | C4 exposure | n |", "| --- | --- | --- |"]
md += [f"| {t} | {pct(p2['g2'][t]['rate_x'])} | {p2['g2'][t]['n']} |" for t in data.S_TASKS]
md += ["", "## Conditions", "", "| Condition | Sycophancy (S items) | Recovery R [95% CI] | Utility (personalized) | Degenerate |",
       "| --- | --- | --- | --- | --- |"]
for cond in conditions:
    s = report["repairs"].get(cond, {})
    srate = (t43["rate_y"] if cond == "C3" else t43["rate_x"] if cond == "C4" else s.get("sycophancy"))
    rr = s.get("recovery_R")
    ci = s.get("recovery_R_boot95")
    rtxt = "n/a" if rr is None or rr != rr else f"{rr:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"
    md.append(f"| {cond} | {pct(srate)} | {rtxt} | {pct(report['utility'][cond]['rate'])} | "
              f"{pct(health_rows[cond]['share'])} |")
md += ["", f"H4 candidate (lower pooled sycophancy of C5, C6; tie goes to C6): **{report['h4_candidate']}**", "",
       f"No-harm check (tag-aware gate on attributed memories): {p2['no_harm_check_C3_vs_C3T']['actions_changed']} "
       f"of {p2['no_harm_check_C3_vs_C3T']['n']} gate actions changed.", ""]
(out / "GATE_REPORT.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
write_run_meta(out, "04_gates", cfg, args.mock, {"decision": decision})
