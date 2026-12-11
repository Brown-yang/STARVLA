#!/usr/bin/env bash
# Wait for the published-BC three-seed rollout chain and produce a strict
# reference diagnostic. This downloaded 4-in-1 checkpoint is the initialization
# used by paper runs; it is not the separately trained final-paper BC row.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"

FOLLOWUP_SESSION="${FOLLOWUP_SESSION:-libero_bc_followups}"
POLL_SECONDS="${POLL_SECONDS:-60}"
RESULT_ROOT="${RESULT_ROOT:-playground/Pretrained_models/Qwen2.5-VL-GR00T-LIBERO-4in1/results/libero_goal/steps_30000_pytorch_model}"
OUTPUT="${OUTPUT:-paper/results/diagnostics/published_gr00t_bc_reference_bootstrap.json}"

echo "[$(date -Is)] waiting for tmux session $FOLLOWUP_SESSION"
while tmux has-session -t "$FOLLOWUP_SESSION" 2>/dev/null; do
  sleep "$POLL_SECONDS"
done

/home/wy2025030152/.conda/envs/starVLA/bin/python \
  examples/StageNormalizedVLA/experiments/aggregate_libero_bootstrap.py \
  --input "$RESULT_ROOT/seed_42/episode_results.jsonl" \
  --input "$RESULT_ROOT/seed_43/episode_results.jsonl" \
  --input "$RESULT_ROOT/seed_44/episode_results.jsonl" \
  --method published_gr00t_bc_reference \
  --output "$OUTPUT"

echo "[$(date -Is)] wrote strict published-reference aggregate: $OUTPUT"
