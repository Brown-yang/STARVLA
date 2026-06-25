#!/usr/bin/env bash
set -euo pipefail

STARVLA_DIR="${STARVLA_DIR:-$(cd "$(dirname "$0")/../../.." && pwd)}"
LIBERO_HOME="${LIBERO_HOME:-}"
LIBERO_PYTHON="${LIBERO_PYTHON:-python}"
CKPT="${CKPT:-${STARVLA_DIR}/playground/Checkpoints/libero_example/checkpoints/steps_50000_pytorch_model.pt}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-6694}"
TASK_SUITE_NAME="${TASK_SUITE_NAME:-libero_goal}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-50}"
MUJOCO_GL_VALUE="${MUJOCO_GL_VALUE:-egl}"
PYOPENGL_PLATFORM_VALUE="${PYOPENGL_PLATFORM_VALUE:-egl}"
LIBERO_CONFIG_DIR="${LIBERO_CONFIG_DIR:-${STARVLA_DIR}/playground/LIBERO_CONFIG}"
SAVE_VIDEOS="${SAVE_VIDEOS:-0}"
NUM_DDIM_STEPS="${NUM_DDIM_STEPS:-10}"

if [[ -z "${LIBERO_HOME}" ]]; then
  echo "LIBERO_HOME is required."
  echo "Example: LIBERO_HOME=/path/to/LIBERO LIBERO_PYTHON=/path/to/python bash $0"
  exit 1
fi

cd "${STARVLA_DIR}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_DIR}"
export PYTHONPATH="${PYTHONPATH:-}:${LIBERO_HOME}:${STARVLA_DIR}"
export MUJOCO_GL="${MUJOCO_GL_VALUE}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM_VALUE}"
unset CUDA_DEVICE_MEMORY_SHARED_CACHE

FOLDER_NAME="$(echo "${CKPT}" | awk -F'/' '{print $(NF-2)"_"$(NF-1)"_"$NF}')"
MODEL_ROOT="$(echo "${CKPT}" | awk -F'/checkpoints/' '{print $1}')"
VIDEO_OUT_PATH="${MODEL_ROOT}/results/${TASK_SUITE_NAME}/${FOLDER_NAME}"
RESULTS_PATH="${VIDEO_OUT_PATH}/task_results.jsonl"
EPISODE_RESULTS_PATH="${VIDEO_OUT_PATH}/episode_results.jsonl"
STAGE_ROLLOUT_PATH="${VIDEO_OUT_PATH}/predicted_stage_rollout.jsonl"

EXTRA_ARGS=()
if [[ "${SAVE_VIDEOS}" != "1" ]]; then
  EXTRA_ARGS+=(--args.no-save-videos)
fi

"${LIBERO_PYTHON}" ./examples/LIBERO/eval_files/eval_libero.py \
  --args.pretrained-path "${CKPT}" \
  --args.host "${HOST}" \
  --args.port "${PORT}" \
  --args.task-suite-name "${TASK_SUITE_NAME}" \
  --args.num-trials-per-task "${NUM_TRIALS_PER_TASK}" \
  --args.num-ddim-steps "${NUM_DDIM_STEPS}" \
  --args.video-out-path "${VIDEO_OUT_PATH}" \
  --args.results-path "${RESULTS_PATH}" \
  --args.episode-results-path "${EPISODE_RESULTS_PATH}" \
  --args.stage-rollout-path "${STAGE_ROLLOUT_PATH}" \
  "${EXTRA_ARGS[@]}"
