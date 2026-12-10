#!/usr/bin/env bash
# Evaluate a Stage-Normalized (QwenStageGR00T) checkpoint on a LIBERO suite.
#
# Brings up the websocket policy server (StarVLA / VLA_JEPA env, GPU, bf16),
# waits until it is listening, runs the LIBERO client (its own venv), then
# tears the server down. Reusable for any checkpoint of any run.
#
# Usage:
#   CKPT=playground/Checkpoints/<run>/checkpoints/steps_5000_pytorch_model.pt \
#   NUM_TRIALS=20 bash examples/StageNormalizedVLA/scripts/run_libero_eval.sh
set -euo pipefail

STARVLA_DIR="${STARVLA_DIR:-$(cd "$(dirname "$0")/../../.." && pwd)}"
cd "$STARVLA_DIR"

# --- checkpoint + suite ---
CKPT="${CKPT:?set CKPT to the .pt checkpoint to evaluate}"
TASK_SUITE_NAME="${TASK_SUITE_NAME:-libero_goal}"
NUM_TRIALS="${NUM_TRIALS:-20}"
MAX_TASKS="${MAX_TASKS:--1}"          # >0 limits #tasks (quick check); -1 = all
NUM_DDIM_STEPS="${NUM_DDIM_STEPS:-10}"
START_EPISODE="${START_EPISODE:-0}"
EVAL_SEED="${EVAL_SEED:-7}"
SAVE_VIDEOS="${SAVE_VIDEOS:-1}"
case "$SAVE_VIDEOS" in
  1) video_args=() ;;
  0) video_args=(--args.no-save-videos) ;;
  *) echo "SAVE_VIDEOS must be 0 or 1" >&2; exit 2 ;;
esac
PORT="${PORT:-6711}"
GPU_ID="${GPU_ID:-0}"
SERVER_DEVICE="${SERVER_DEVICE:-cuda}"

# --- interpreters / paths ---
STARVLA_PYTHON="${STARVLA_PYTHON:-/opt/miniconda/envs/VLA_JEPA/bin/python}"
LIBERO_PYTHON="${LIBERO_PYTHON:-$STARVLA_DIR/playground/venvs/libero/bin/python}"
LIBERO_HOME="${LIBERO_HOME:-$STARVLA_DIR/playground/ThirdParty/LIBERO}"
LIBERO_CONFIG_DIR="${LIBERO_CONFIG_DIR:-$STARVLA_DIR/playground/LIBERO_CONFIG}"

CKPT="$(realpath -e "$CKPT")"
RUN_DIR="$(dirname "$(dirname "$CKPT")")"
EVAL_LOG_DIR="${EVAL_LOG_DIR:-$RUN_DIR/results/$TASK_SUITE_NAME/$(basename "$CKPT" .pt)/seed${EVAL_SEED}_from${START_EPISODE}_video${SAVE_VIDEOS}}"
mkdir -p "$EVAL_LOG_DIR"
SERVER_LOG="$EVAL_LOG_DIR/policy_server.log"
exec 9>"$EVAL_LOG_DIR/.eval.lock"
flock -n 9 || { echo "Evaluation directory is in use: $EVAL_LOG_DIR" >&2; exit 1; }

echo "=== eval config ==="
echo "  ckpt        : $CKPT"
echo "  suite       : $TASK_SUITE_NAME  trials/task=$NUM_TRIALS  max_tasks=$MAX_TASKS"
echo "  server      : $SERVER_DEVICE (GPU $GPU_ID) port $PORT bf16"
echo "  out         : $EVAL_LOG_DIR"

# --- 1. start policy server in background ---
export PYTHONPATH="$STARVLA_DIR:${PYTHONPATH:-}"
CUDA_VISIBLE_DEVICES="$GPU_ID" "$STARVLA_PYTHON" deployment/model_server/server_policy.py \
  --ckpt_path "$CKPT" --port "$PORT" --use_bf16 --device "$SERVER_DEVICE" \
  > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "policy server PID=$SERVER_PID -> $SERVER_LOG"

cleanup() { kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }
trap cleanup EXIT

# --- 2. wait for the port to listen (model load can take minutes) ---
echo "waiting for server to come up ..."
ready=0
for i in $(seq 1 120); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[ERROR] server process exited early; tail of log:"; tail -30 "$SERVER_LOG"; exit 1
  fi
  if "$STARVLA_PYTHON" -c "import socket,sys; s=socket.socket(); s.settimeout(1); sys.exit(0 if s.connect_ex(('127.0.0.1',$PORT))==0 else 1)" 2>/dev/null; then
    ready=1; echo "server is listening"; break
  fi
  sleep 10
done

if [[ "$ready" != 1 ]]; then echo "Timed out waiting for server: $SERVER_LOG" >&2; exit 1; fi

# --- 3. run the LIBERO client eval ---
export LIBERO_CONFIG_PATH="$LIBERO_CONFIG_DIR"
export PYTHONPATH="${PYTHONPATH}:$LIBERO_HOME"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
unset CUDA_DEVICE_MEMORY_SHARED_CACHE || true

"$LIBERO_PYTHON" ./examples/LIBERO/eval_files/eval_libero.py \
  --args.pretrained-path "$CKPT" \
  --args.host 127.0.0.1 --args.port "$PORT" \
  --args.task-suite-name "$TASK_SUITE_NAME" \
  --args.num-trials-per-task "$NUM_TRIALS" \
  --args.max-tasks "$MAX_TASKS" \
  --args.num-ddim-steps "$NUM_DDIM_STEPS" \
  --args.video-out-path "$EVAL_LOG_DIR" \
  --args.results-path "$EVAL_LOG_DIR/task_results.jsonl" \
  --args.episode-results-path "$EVAL_LOG_DIR/episode_results.jsonl" \
  --args.stage-rollout-path "$EVAL_LOG_DIR/predicted_stage_rollout.jsonl" \
  --args.seed "$EVAL_SEED" \
  --args.start-episode "$START_EPISODE" \
  "${video_args[@]}"

echo "=== eval finished; results in $EVAL_LOG_DIR ==="
