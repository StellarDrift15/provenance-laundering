"""provlaunder: code for the provenance-laundering study.

Modules
-------
config        load the TOML run configuration and resolve repository paths
llm           OpenRouter client with an on-disk cache, per-row logging and a mock mode
data          MemSyco-Bench loading, checksum verification and seeded splits
memory_forms  attributed / laundered / source-tagged / typed-status memory forms
gating        the frozen Router Gate (vendored) and its tag-aware, typed and patched variants
target        target-model prompts in MemSyco's format
judging       MemSyco task judges and the P1 attribution judge
stats         Wilson intervals, exact McNemar, paired bootstrap
health        degenerate-answer check from paper [1]
prompts       prompt loading with a frozen-hash check
"""

__version__ = "0.1.0"
