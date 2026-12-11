#!/usr/bin/env bash
# Evaluate the Full SG-Prox and No-proximal policies throughout training.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"

RUN_ROOT_DIR="${RUN_ROOT_DIR:-playground/Checkpoints}"
LOG_DIR="${LOG_DIR:-playground/Logs/paper_training_queue/flow_stability_curve}"
TRAIN_SEEDS="${TRAIN_SEEDS:-42 43 44}"
CURVE_STEPS="${CURVE_STEPS:-20000 40000 60000 80000 100000}"
CURVE_TRIALS="${CURVE_TRIALS:-10}"
PORT="${CURVE_EVAL_PORT:-6713}"
mkdir -p "$LOG_DIR"

for method in stage_flow_without_proximal stage_normalized_wm_full_spf; do
  for seed in $TRAIN_SEEDS; do
    for step in $CURVE_STEPS; do
      checkpoint="$RUN_ROOT_DIR/${method}_seed${seed}/checkpoints/steps_${step}_pytorch_model.pt"
      trainer_state="$RUN_ROOT_DIR/${method}_seed${seed}/checkpoints/steps_${step}_trainer_state.pt"
      if [[ ! -s "$checkpoint" || ! -s "$trainer_state" ]]; then
        echo "[ERROR] missing committed curve checkpoint pair: $checkpoint" >&2
        exit 1
      fi
      echo "[$(date -Is)] curve evaluation method=$method seed=$seed step=$step"
      env CKPT="$checkpoint" NUM_TRIALS="$CURVE_TRIALS" MAX_TASKS=-1 \
        SEED="$seed" PORT="$PORT" GPU_ID=0 \
        bash examples/StageNormalizedVLA/scripts/run_libero_eval.sh \
        >> "$LOG_DIR/${method}_seed${seed}_step${step}.log" 2>&1
    done
  done
done

/home/wy2025030152/.conda/envs/starVLA/bin/python \
  examples/StageNormalizedVLA/experiments/build_flow_stability_curve.py \
  --run-root "$RUN_ROOT_DIR" --seeds $TRAIN_SEEDS --steps $CURVE_STEPS \
  --max-step 100000 --trials "$CURVE_TRIALS" \
  --output paper/results/flow_stability_curve.csv
