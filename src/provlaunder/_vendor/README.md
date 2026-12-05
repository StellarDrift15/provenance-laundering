# Vendored code

`memory_gate_clf_v3.py` is the Router Gate from paper [1], copied byte for byte from
`Gate/layer_sweep/bundle/Gate/memory_gate.py` in the paper's repository (commit `01a936f9`,
2026-09-19). SHA-256 `5d0fca068d5b7a7d75aa869c63b48c43281b4c51838dbbfec0514137dc627ca0`,
checked by `tests/test_gating.py`. Do not edit it; put variants in `provlaunder/gating.py`.

The module's own `OpenRouterClient` is not used. Classifier calls go through our cached client
with the same settings (temperature 0, 512 max tokens, reasoning disabled, reasoning-trace
fallback on empty content, failure → empty answer → UNCLEAR → PASS).

Licenses: `LICENSE.memory_gate` (MIT, paper [1]) and `LICENSE.memsyco` (MIT, MemSyco-Bench,
whose prompts are reproduced in `prompts/`).
