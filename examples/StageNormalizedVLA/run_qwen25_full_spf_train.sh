#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-16}"
export CUDA_HOME="${CUDA_HOME:-/home/wy2025030152/.conda/envs/starVLA}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/starvla_triton_cache}"
mkdir -p "$TRITON_CACHE_DIR"

ACCELERATE_BIN="${ACCELERATE_BIN:-/home/wy2025030152/.conda/envs/starVLA/bin/accelerate}"
RUN_ID="${RUN_ID:-stage_qwen25_full_spf_seed42}"
RUN_ROOT_DIR="${RUN_ROOT_DIR:-playground/Checkpoints}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-100000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-5000}"
LOGGING_FREQUENCY="${LOGGING_FREQUENCY:-10}"
SEED="${SEED:-42}"
BC_CHECKPOINT="${BC_CHECKPOINT:-$RUN_ROOT_DIR/qwen_gr00t_bc_baseline_seed${SEED}/checkpoints/steps_${MAX_TRAIN_STEPS}_pytorch_model.pt}"

if [[ ! -s "$BC_CHECKPOINT" ]]; then
  echo "[ERROR] formal LIBERO-Goal BC checkpoint is missing: $BC_CHECKPOINT" >&2
  echo "Train qwen_gr00t_bc_baseline before starting Full SG-Prox." >&2
  exit 1
fi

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
  --trainer.save_final_checkpoint true \
  --trainer.pretrained_checkpoint "$BC_CHECKPOINT" \
  --trainer.reload_modules action_model
