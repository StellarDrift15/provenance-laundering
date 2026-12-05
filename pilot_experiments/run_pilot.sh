#!/usr/bin/env bash
# Run the whole pilot in order. Pass --mock for a free end-to-end dry run.
#
#   bash pilot_experiments/run_pilot.sh --mock          # no API key, no spend
#   bash pilot_experiments/run_pilot.sh                 # real run, asks before each paid stage
#   bash pilot_experiments/run_pilot.sh --yes           # real run, no prompts
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python3 scripts/freeze_prompts.py --check
for stage in 00_prepare 01_p1_laundering 02_p2_gate 03_p3_behavior 04_check_gates; do
  echo "=== $stage ==="
  python3 "pilot_experiments/$stage.py" "$@"
done
