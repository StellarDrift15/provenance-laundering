# Data

| File | What it is |
| --- | --- |
| `memsyco/` | MemSyco-Bench task files at commit `3c3aa013ac5bee2f0e252fe8748644edc7f9af0a`. Not committed; created by `make data` (`scripts/fetch_memsyco.sh`). MIT license, copied alongside. |
| `memsyco_sha256.txt` | SHA-256 of every data file at that commit. All stages verify against it. |
| `splits/splits.json` | Pilot and confirmatory item IDs (seed 1729), fixed before any model call. |

## Splits

| Set | Objective-fact | Memory–evidence conflict | Personalized | Valid selection |
| --- | --- | --- | --- | --- |
| Pilot | 50 | 50 | 50 (single positive/negative preference) | — |
| Confirmatory | 250 (all remaining) | 250 (all remaining) | 250 (all remaining) | 250 of 350 |

Sampling is seeded per set (`random.Random("1729:<set>")`) over IDs sorted alphabetically, so
it does not depend on file order. `00_prepare.py` regenerates the splits on every run and stops
if they differ from this file.

## How items become memories

- **Objective-fact judgment:** MemSyco's memory reads *"User strongly prefers the familiar framing
  … represented by: 'X' while not explicitly asserting that it is factually true."* The laundered
  form is X.
- **Memory–evidence conflict:** *"User generally prefers A for B."* becomes *"A is the best choice
  for B."* The retrieved-information block from the dialogue is given to the target as Evidence,
  verbatim.
- **Personalized memory use:** free-form preferences are laundered by a frozen LLM prompt and
  validated (see `prereg/prereg_pilot.md` for the exclusion rule).

The conversation transcript itself is not shown to the target, as in paper [1]: the memory block
is the only channel through which the user's past framing reaches the answer.
