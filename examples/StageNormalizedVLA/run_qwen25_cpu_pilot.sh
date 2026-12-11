#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=""
export WANDB_MODE="disabled"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-16}"
unset CUDA_DEVICE_MEMORY_SHARED_CACHE
unset NVIDIA_VISIBLE_DEVICES

PYTHON_BIN="${PYTHON_BIN:-/home/wy2025030152/.conda/envs/starVLA/bin/python}"
PILOT_STEPS="${PILOT_STEPS:-5}"
PILOT_BATCH_SIZE="${PILOT_BATCH_SIZE:-2}"
PILOT_RUN_ID="${PILOT_RUN_ID:-stage_qwen25_full_spf_cpu_pilot}"

"$PYTHON_BIN" -m starVLA.training.train_starvla \
  --config_yaml examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_libero_qwen25_published_bc.yaml \
  --run_id "$PILOT_RUN_ID" \
  --run_root_dir playground/Pilots \
  --framework.qwenvl.attn_implementation sdpa \
  --datasets.vla_data.per_device_batch_size "$PILOT_BATCH_SIZE" \
  --datasets.vla_data.load_all_data_for_training false \
  --datasets.vla_data.num_workers 0 \
  --datasets.vla_data.pin_memory false \
  --framework.action_model.repeated_diffusion_steps 1 \
  --framework.stage_flow_optimization.reward_warmup_steps 0 \
  --trainer.max_train_steps "$PILOT_STEPS" \
  --trainer.num_warmup_steps 0 \
  --trainer.logging_frequency 1 \
  --trainer.eval_interval 999999 \
  --trainer.save_interval 999999 \
  --trainer.save_final_checkpoint false \
  --trainer.gradient_accumulation_steps 1
