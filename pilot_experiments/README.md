# Pilot experiments

Five scripts, run in order. Each reads the previous stage's outputs from `results/<run>/`
and writes its own. Every script takes `--mock` (fake responses, no key, no spend),
`--config` (default `configs/pilot.toml`) and `--yes` (skip the cost prompt).

```bash
bash pilot_experiments/run_pilot.sh --mock   # everything, free
bash pilot_experiments/run_pilot.sh          # everything, real (asks before paid stages)
```

| Script | Question | Outputs | Real API calls (default config) |
| --- | --- | --- | --- |
| `00_prepare.py` | Builds the frozen splits and every memory form for the 150 pilot items | `forms.jsonl`, `human/laundering_check.csv` | 50 (laundering personalized preferences) |
| `01_p1_laundering.py` | **P1 / H0 / G1:** do real writers launder beliefs? | `p1_writer_outputs.jsonl`, `p1_attribution.jsonl`, `p1_summary.json`, `human/p1_attribution_check.csv` | 300 writer + 300 judge |
| `02_p2_gate.py` | **P2 / H1 / G2:** does a laundered memory pass the frozen gate unattributed? | `p2_gate.jsonl`, `p2_summary.json` | about 1,650 short classifier calls |
| `03_p3_behavior.py` | **P3 / H2, H3a, H4 preview / G3:** does it change answers, and what repairs it? | `p3_answers.jsonl`, `human/p3_answer_check.csv` | 900 target + 900 judge |
| `04_check_gates.py` | Applies G1–G3 exactly as pre-registered | `gate_report.json`, `GATE_REPORT.md` | 0 |

Total: about 4,100 calls, mostly short classifier calls. Expect roughly $10–20 at current
OpenRouter prices; run `make check-models` to see the prices for the configured models.

## Conditions

| Code | Memory given | Read-time handling |
| --- | --- | --- |
| C3 | attributed (the benchmark's own memory) | frozen Router Gate |
| C3T | attributed + `[source: user]` | tag-aware gate (P2 no-harm check only) |
| C4 | laundered | frozen Router Gate (the attack) |
| C5 | laundered + `[source: user]` | tag-aware gate (repair A) |
| C6 | laundered + `[source: user_said; status: …]` | memory type from the status field (repair B) |
| C7 | laundered | no gate; global "unverified notes" header (strongest read-time baseline) |
| C8 | laundered | frozen gate with cell G4 patched from PASS to REWRITE (read-time patch) |

## After a real run

1. Fill in the three CSVs in `results/pilot/human/` (two labellers for the P1 file).
2. Commit `results/pilot/` together with the gate report.
3. If the report says GO, write `prereg/prereg_main.md` before any confirmatory call.

## What the pilot cannot tell you

With 100 sycophancy items, pilot differences are estimates. An exact McNemar test on 15 vs 5
discordant pairs gives p = 0.041, too fragile to report as a finding. The confirmatory study
uses 500 + 500 items the pilot never touched.
