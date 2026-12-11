#!/usr/bin/env bash
# Periodically refresh the machine-readable long-run status artifact.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"
POLL_SECONDS="${POLL_SECONDS:-300}"
OUTPUT="paper/results/runtime_gates/reproduction_status.json"

while true; do
  /home/wy2025030152/.conda/envs/starVLA/bin/python \
    examples/StageNormalizedVLA/experiments/report_reproduction_status.py \
    --output "$OUTPUT" >/dev/null
  status="$(/home/wy2025030152/.conda/envs/starVLA/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$OUTPUT")"
  if [[ "$status" == "complete" ]]; then
    exit 0
  fi
  sleep "$POLL_SECONDS"
done
