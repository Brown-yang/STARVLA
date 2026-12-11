#!/usr/bin/env bash
# Post-process all diagnostic figures after the long formal queue completes.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"

RUN_ROOT_DIR="${RUN_ROOT_DIR:-playground/Checkpoints}"
TRAIN_SEEDS="${TRAIN_SEEDS:-42 43 44}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-100000}"
QUEUE_LOG="${QUEUE_LOG:-playground/Logs/paper_training_queue/queue_three_train_seeds.log}"
POLL_SECONDS="${POLL_SECONDS:-120}"
COMPLETION_TEXT="all final-paper training and evaluation rows completed"
DIAGNOSTIC_LOG_DIR="${DIAGNOSTIC_LOG_DIR:-playground/Logs/paper_diagnostics}"
mkdir -p "$DIAGNOSTIC_LOG_DIR"

until [[ -f "$QUEUE_LOG" ]] && grep -Fq "$COMPLETION_TEXT" "$QUEUE_LOG"; do
  sleep "$POLL_SECONDS"
done

latent_inputs=()
for method in fixed_horizon_wm stage_normalized_wm; do
  for seed in $TRAIN_SEEDS; do
    artifact="paper/raw_diagnostics/latent_transitions/${method}_seed${seed}.csv"
    if [[ ! -s "$artifact" ]]; then
      echo "[ERROR] missing latent diagnostic: $artifact" >&2
      exit 1
    fi
    latent_inputs+=("$artifact")
  done
done
/home/wy2025030152/.conda/envs/starVLA/bin/python \
  examples/StageNormalizedVLA/experiments/analyze_latent_quality.py \
  --input "${latent_inputs[@]}" --output paper/results/latent_quality.csv

env RUN_ROOT_DIR="$RUN_ROOT_DIR" TRAIN_SEEDS="$TRAIN_SEEDS" \
  bash examples/StageNormalizedVLA/scripts/evaluate_flow_stability_curve.sh \
  >> "$DIAGNOSTIC_LOG_DIR/flow_stability_curve.log" 2>&1

env RUN_ROOT_DIR="$RUN_ROOT_DIR" MAX_TRAIN_STEPS="$MAX_TRAIN_STEPS" \
  bash examples/StageNormalizedVLA/scripts/evaluate_qualitative_rollouts.sh \
  >> "$DIAGNOSTIC_LOG_DIR/qualitative_rollouts.log" 2>&1

/home/wy2025030152/.conda/envs/starVLA/bin/python \
  examples/StageNormalizedVLA/experiments/build_final_paper_tables.py \
  --results-dir paper/results --output-dir paper/results

full_eval="$RUN_ROOT_DIR/stage_normalized_wm_full_spf_seed42/results/libero_goal/steps_${MAX_TRAIN_STEPS}_pytorch_model/seed_42/episode_results.jsonl"
bc_eval="$RUN_ROOT_DIR/qwen_gr00t_bc_baseline_seed42/results/libero_goal/steps_${MAX_TRAIN_STEPS}_pytorch_model/seed_42/episode_results.jsonl"
/home/wy2025030152/.conda/envs/starVLA/bin/python \
  examples/StageNormalizedVLA/experiments/analyze_efficiency_costs.py \
  --experiment stage_normalized_wm_full_spf_seed42 \
  --train-log "$RUN_ROOT_DIR/stage_normalized_wm_full_spf_seed42/summary.jsonl" \
  --inference-log "$full_eval" --baseline-inference-log "$bc_eval" \
  --stage-annotation-model "Qwen3-VL-4B local substitute (offline)" \
  --model-config examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_libero_qwen25_published_bc.yaml \
  --output paper/results/efficiency_costs.csv

/home/wy2025030152/.conda/envs/starVLA/bin/python \
  examples/StageNormalizedVLA/experiments/plot_reproduction_figures.py \
  --results-dir paper/results --output-dir paper/figures/reproduction

/home/wy2025030152/.conda/envs/starVLA/bin/python \
  examples/StageNormalizedVLA/experiments/audit_reproduction.py

/home/wy2025030152/.conda/envs/starVLA/bin/python \
  examples/StageNormalizedVLA/experiments/report_reproduction_status.py

echo "[$(date -Is)] all runnable paper diagnostics completed"
