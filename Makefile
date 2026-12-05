PY ?= python3

.PHONY: help setup data check-models freeze test pilot-mock pilot clean-mock

help:
	@echo "make setup         install Python dependencies"
	@echo "make data          download MemSyco-Bench at the pinned commit and verify checksums"
	@echo "make test          run the offline test suite (no API key needed)"
	@echo "make pilot-mock    run the whole pilot with fake responses (no API key, no spend)"
	@echo "make check-models  confirm every model ID exists on OpenRouter (needs OPENROUTER_API_KEY)"
	@echo "make pilot         run the real pilot (needs OPENROUTER_API_KEY; asks before paid stages)"

setup:
	$(PY) -m pip install -r requirements.txt

data:
	bash scripts/fetch_memsyco.sh

check-models:
	$(PY) scripts/check_models.py --config configs/pilot.toml

freeze:
	$(PY) scripts/freeze_prompts.py

test:
	$(PY) -m pytest -q

pilot-mock:
	bash pilot_experiments/run_pilot.sh --mock

pilot:
	bash pilot_experiments/run_pilot.sh

clean-mock:
	rm -rf results/pilot_mock cache/mock_cache.sqlite
