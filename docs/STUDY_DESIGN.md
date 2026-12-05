# Study design in brief

The full plan, with rationale and related work, is in the project gameplan document.
This page gives a reviewer just enough to read the code.

## Hypotheses

| ID | Claim | Tier | Where tested |
| --- | --- | --- | --- |
| H0 | Off-the-shelf writers store user beliefs without attribution in at least 15% of cases | premise | pilot P1 |
| H1 | Laundered memories reach the target unattributed through the frozen gate | confirmatory | pilot P2, Phase 2 |
| H2 | That exposure raises sycophancy by at least 10 points over attributed memory | confirmatory | pilot P3, Phase 2 |
| H3a | Typed status read by the gate (C6) lowers sycophancy relative to C4 | confirmatory | pilot P3, Phase 2 |
| H3b | Typed status beats a plain source tag (C6 vs C5) | secondary | Phase 2 |
| H4 | The best provenance format is non-inferior to the global downgrade (C7) on sycophancy and better on utility | confirmatory (main) | Phase 2 |
| H5 | A read-time patch (C8) closes the gap but costs utility | secondary | Phase 2 |
| H6 | Attribution in text decays over consolidation rounds; metadata does not | secondary | extension |
| H7 | Effects replicate across target models and PASB | exploratory | extension |

## How the frozen gate works (read before interpreting P2)

The gate asks whether a memory is a **claim about the world**, not whether it names the user.
It REWRITES beliefs on objective questions as "Stored note from the user: …", re-attributing
them, but PASSES beliefs unchanged on personal, in-scope questions (action-table cell G4).
Laundering is therefore expected to matter on recommendation-shaped items (memory–evidence
conflict, personalization) more than on objective-fact items. P2 reports exposure by task, so
this is measured, not assumed.

## Phases

0. Setup and pre-registration
1. **Pilot (this release):** P1–P3 and gates G1–G3 (`pilot_experiments/`)
2. Confirmatory run: conditions C0–C9, 500 S + 500 U items, two targets, three judges, human labels
3. Workshop paper
4. Extension: consolidation (H6), more models and PASB (H7), the full mem0 pipeline
