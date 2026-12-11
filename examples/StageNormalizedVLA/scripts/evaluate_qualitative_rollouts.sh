#!/usr/bin/env bash
# Generate a small, auditable video set for the Figure 7 reproduction.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"

RUN_ROOT_DIR="${RUN_ROOT_DIR:-playground/Checkpoints}"
SEED="${QUALITATIVE_SEED:-42}"
STEP="${MAX_TRAIN_STEPS:-100000}"
PORT="${QUALITATIVE_PORT:-6714}"
CHECKPOINT="$RUN_ROOT_DIR/stage_normalized_wm_full_spf_seed${SEED}/checkpoints/steps_${STEP}_pytorch_model.pt"
if [[ ! -s "$CHECKPOINT" ]]; then
  echo "[ERROR] missing Full SG-Prox checkpoint: $CHECKPOINT" >&2
  exit 1
fi

env CKPT="$CHECKPOINT" NUM_TRIALS=1 MAX_TASKS=4 SEED="$SEED" PORT="$PORT" \
  GPU_ID=0 SAVE_VIDEOS=true LOG_STAGE_GOAL_VECTORS=true \
  EVAL_TAG=qualitative_figure7 RESUME=true \
  bash examples/StageNormalizedVLA/scripts/run_libero_eval.sh

output_dir="$RUN_ROOT_DIR/stage_normalized_wm_full_spf_seed${SEED}/results/libero_goal/steps_${STEP}_pytorch_model/seed_${SEED}/qualitative_figure7"
video_count="$(find "$output_dir" -maxdepth 1 -name 'rollout_*.mp4' -type f | wc -l)"
if [[ "$video_count" -ne 4 || ! -s "$output_dir/predicted_stage_rollout.jsonl" ]]; then
  echo "[ERROR] incomplete qualitative artifact: videos=$video_count dir=$output_dir" >&2
  exit 1
fi
/home/wy2025030152/.conda/envs/starVLA/bin/python \
  examples/StageNormalizedVLA/experiments/extract_qualitative_stage_frames.py \
  --rollout "$output_dir/predicted_stage_rollout.jsonl" \
  --video-dir "$output_dir" \
  --output-dir paper/results/qualitative_stage_frames \
  --manifest paper/results/qualitative_stage_frames_manifest.jsonl
echo "[$(date -Is)] verified Figure-7 qualitative artifacts in $output_dir"
