#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-16}"

ACCELERATE_BIN="${ACCELERATE_BIN:-/opt/miniconda/envs/VLA_JEPA/bin/accelerate}"
RUN_ID="${RUN_ID:-stage_qwen25_full_spf_seed42}"
RUN_ROOT_DIR="${RUN_ROOT_DIR:-playground/Checkpoints}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-100000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-5000}"
LOGGING_FREQUENCY="${LOGGING_FREQUENCY:-10}"

"$ACCELERATE_BIN" launch \
  --num_processes 1 \
  --num_machines 1 \
  --mixed_precision no \
  --dynamo_backend no \
  -m starVLA.training.train_starvla \
  --config_yaml examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_libero_qwen25_published_bc.yaml \
  --run_id "$RUN_ID" \
  --run_root_dir "$RUN_ROOT_DIR" \
  --trainer.is_resume true \
  --trainer.max_train_steps "$MAX_TRAIN_STEPS" \
  --trainer.save_interval "$SAVE_INTERVAL" \
  --trainer.logging_frequency "$LOGGING_FREQUENCY" \
  --trainer.save_final_checkpoint true
