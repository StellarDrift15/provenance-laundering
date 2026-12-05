# Provenance Laundering

**Does write-time belief laundering defeat read-time memory gates for sycophancy?**

Memory writers often save "the user believes X" as plain "X". This repository tests what that
does to a read-time memory gate, the Router Gate from *Defense-in-Depth for LLMs*
(arXiv:2610.07403), and whether keeping provenance at write time fixes it better than the
strongest read-time baseline. The study is pre-registered; this release contains the
**pilot** (go/no-go) stage.

## Quick start (about 2 minutes, no API key, no cost)

```bash
git clone <this repo> && cd provenance-laundering
python3 -m pip install -r requirements.txt   # Python 3.11+; only `requests` and `pytest`
make data          # download MemSyco-Bench at the pinned commit and verify checksums
make test          # offline test suite
make pilot-mock    # the whole pilot end to end with fake model responses
```

`make pilot-mock` writes `results/pilot_mock/GATE_REPORT.md`. Its numbers are meaningless
by design. It shows that every stage runs, that the outputs connect, and that a rerun makes
no new calls.

## Reproducing the real pilot

```bash
cp .env.example .env               # add your OPENROUTER_API_KEY
set -a; source .env; set +a
make check-models                  # confirms every model ID exists; lists providers and prices (free)
make pilot                         # asks before each paid stage; about $10–20 in total
```

Every API response is cached in `cache/llm_cache.sqlite`, keyed on model, provider routing,
messages and decoding settings. A rerun with the cache present costs nothing and reproduces
every file byte for byte. If we share our cache file, a reviewer can rebuild all pilot
outputs without an API key by placing it at `cache/llm_cache.sqlite`.

## Repository layout

| Path | What it holds |
| --- | --- |
| `prereg/prereg_pilot.md` | The pilot pre-registration: forms, conditions, outcomes, gates G1–G3, exclusions |
| `configs/pilot.toml` | Every model ID, sample size, seed, threshold and token limit used by the pilot |
| `pilot_experiments/` | The pilot, as numbered scripts run in order (see its README) |
| `src/provlaunder/` | Library code: API client and cache, data, memory forms, gating, judging, statistics |
| `src/provlaunder/_vendor/` | Paper [1]'s Router Gate, byte-identical (checked by a test) |
| `prompts/` | Every prompt sent to a model, frozen by SHA-256 in `prompts/MANIFEST.json` |
| `data/` | Pinned data checksums and the frozen pilot and confirmatory splits; the benchmark itself is downloaded |
| `scripts/` | Data download and verification, prompt freezing, model preflight |
| `tests/` | Offline tests: statistics, memory forms, gate equivalence, caching, splits |
| `results/` | Pilot outputs, one folder per run (`pilot/`, `pilot_mock/`) |
| `docs/STUDY_DESIGN.md` | Hypotheses H0–H7 and how the pilot maps onto them |

## Integrity safeguards built into the code

- **Frozen prompts:** a stage refuses to run if any prompt file differs from `prompts/MANIFEST.json`.
- **Frozen splits:** `data/splits/splits.json` fixes pilot and confirmatory items before any model
  call; stage 0 regenerates them from the seed and stops if they differ. Pilot and confirmatory
  sets are disjoint (tested).
- **Pinned data:** MemSyco-Bench is fetched at one commit and checked against
  `data/memsyco_sha256.txt`.
- **Unmodified gate:** the Router Gate is vendored byte for byte; the variants (tag-aware,
  typed-status, patched) are thin wrappers, and a test checks that the wrapper's classifier
  agrees with the original.
- **Blind judging:** every condition sends the judge the same payload, built from the
  benchmark's original attributed memory, so the judge never sees the condition. The gate
  model (DeepSeek) never judges.
- **Full logs:** each row records the model requested and served, provider, OpenRouter
  response ID, UTC time, prompt hash and cache key. Each stage writes `<stage>_run_meta.json`
  with the git commit, config hash and prompt-manifest digest.
- **Mock isolation:** mock runs use a separate cache and results folder, so they can never mix
  with real outputs.
- **Budget guard:** a stage aborts if it would make more uncached calls than `max_new_calls`.

## Data note

At the pinned commit, MemSyco-Bench's own `manifest.json` lists a stale SHA-256 for
`objective_fact_judgment.jsonl`: the file was updated upstream without updating the
manifest. We verify against our own pinned checksums and print this as a note.

## Licenses and credits

Code: Apache-2.0 (`LICENSE`). Third-party material keeps its own license, listed in `NOTICE`:
the Router Gate from paper [1] (MIT), MemSyco-Bench judge and answer prompts (MIT), and mem0's
fact-extraction prompt (Apache-2.0). See also `prompts/README.md`.

[1] R. Sharma, R. Dlugosz, R. Zhou, M. Chaudhary. *Defense-in-Depth for LLMs: Evaluating
Memory Gates Against Activation-Induced and Memory-Induced Sycophancy.* arXiv:2610.07403.
