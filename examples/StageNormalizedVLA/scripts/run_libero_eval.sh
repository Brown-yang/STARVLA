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
MAX_TASKS="${MAX_TASKS:--1}"          # >0 limits #tasks (quick check); -1 = all
NUM_DDIM_STEPS="${NUM_DDIM_STEPS:-10}"
START_EPISODE="${START_EPISODE:-0}"
if [[ -z "${EVAL_SEED:-}" && -n "${SEED:-}" && "$START_EPISODE" == 0 ]]; then
  EVAL_SEED="$SEED"
  SAVE_VIDEOS="${SAVE_VIDEOS:-0}"
  NUM_TRIALS="${NUM_TRIALS:-50}"
  legacy_cohort=1
else
  EVAL_SEED="${EVAL_SEED:-7}"
  SAVE_VIDEOS="${SAVE_VIDEOS:-1}"
  NUM_TRIALS="${NUM_TRIALS:-20}"
  legacy_cohort=0
fi
case "$SAVE_VIDEOS" in
  1|true) SAVE_VIDEOS=1 ;;
  0|false) SAVE_VIDEOS=0 ;;
  *) echo "SAVE_VIDEOS must be 0, 1, false, or true" >&2; exit 2 ;;
esac
cohort="seed${EVAL_SEED}_from${START_EPISODE}_video${SAVE_VIDEOS}"
if [[ "$legacy_cohort" == 1 ]]; then cohort="seed_${EVAL_SEED}"; fi
PORT="${PORT:-6711}"
GPU_ID="${GPU_ID:-0}"
SERVER_DEVICE="${SERVER_DEVICE:-cuda}"
EVAL_TAG="${EVAL_TAG:-}"
RESUME="${RESUME:-true}"
LOG_STAGE_GOAL_VECTORS="${LOG_STAGE_GOAL_VECTORS:-false}"

# --- interpreters / paths ---
STARVLA_PYTHON="${STARVLA_PYTHON:-/home/wy2025030152/.conda/envs/starVLA/bin/python}"
LIBERO_PYTHON="${LIBERO_PYTHON:-$STARVLA_DIR/playground/venvs/libero/bin/python}"
LIBERO_HOME="${LIBERO_HOME:-$STARVLA_DIR/playground/ThirdParty/LIBERO}"
LIBERO_CONFIG_DIR="${LIBERO_CONFIG_DIR:-$STARVLA_DIR/playground/LIBERO_CONFIG}"

CKPT="$(realpath -e "$CKPT")"
RUN_DIR="$(dirname "$(dirname "$CKPT")")"
default_eval_dir="$RUN_DIR/results/$TASK_SUITE_NAME/$(basename "$CKPT" .pt)/$cohort"
if [[ -n "$EVAL_TAG" ]]; then
  default_eval_dir="$default_eval_dir/$EVAL_TAG"
fi
EVAL_LOG_DIR="${EVAL_LOG_DIR:-$default_eval_dir}"
mkdir -p "$EVAL_LOG_DIR"
SERVER_LOG="$EVAL_LOG_DIR/policy_server.log"
exec 9>"$EVAL_LOG_DIR/.eval.lock"
flock -n 9 || { echo "Evaluation directory is in use: $EVAL_LOG_DIR" >&2; exit 1; }

echo "=== eval config ==="
echo "  ckpt        : $CKPT"
echo "  suite       : $TASK_SUITE_NAME  trials/task=$NUM_TRIALS  max_tasks=$MAX_TASKS seed=$EVAL_SEED"
echo "  server      : $SERVER_DEVICE (GPU $GPU_ID) port $PORT bf16"
echo "  out         : $EVAL_LOG_DIR"

# --- 1. start policy server in background ---
if ss -H -ltn "sport = :$PORT" 2>/dev/null | rg -q '^LISTEN'; then
  echo "[ERROR] port $PORT is already in use; refusing to connect an evaluation to an unknown server" >&2
  exit 1
fi
export PYTHONPATH="$STARVLA_DIR:${PYTHONPATH:-}"
PYTHONHASHSEED="$EVAL_SEED" CUDA_VISIBLE_DEVICES="$GPU_ID" "$STARVLA_PYTHON" deployment/model_server/server_policy.py \
  --ckpt_path "$CKPT" --port "$PORT" --use_bf16 --device "$SERVER_DEVICE" --seed "$EVAL_SEED" \
  > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "policy server PID=$SERVER_PID -> $SERVER_LOG"

cleanup() { kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; }
trap cleanup EXIT

# --- 2. wait for the port to listen (model load can take minutes) ---
echo "waiting for server to come up ..."
SERVER_READY=0
for i in $(seq 1 120); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[ERROR] server process exited early; tail of log:"; tail -30 "$SERVER_LOG"; exit 1
  fi
  # Inspect the local listen table without opening a raw TCP connection. A raw
  # connect makes the WebSocket server log a misleading InvalidMessage stack
  # trace because no HTTP Upgrade request follows.
  if ss -H -ltn "sport = :$PORT" 2>/dev/null | rg -q '^LISTEN'; then
    SERVER_READY=1
    echo "server is listening (after ${i}0s)"; break
  fi
  sleep 10
done
if [[ "$SERVER_READY" -ne 1 ]]; then
  echo "[ERROR] policy server did not listen on port $PORT within 1200 seconds" >&2
  tail -30 "$SERVER_LOG" >&2 || true
  exit 1
fi

# --- 3. run the LIBERO client eval ---
export LIBERO_CONFIG_PATH="$LIBERO_CONFIG_DIR"
export PYTHONPATH="${PYTHONPATH}:$LIBERO_HOME"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
unset CUDA_DEVICE_MEMORY_SHARED_CACHE || true

eval_flags=(--args.no-action-ensemble)
if [[ "$SAVE_VIDEOS" == 1 ]]; then
  eval_flags+=(--args.save-videos)
else
  eval_flags+=(--args.no-save-videos)
fi
if [[ "$RESUME" == "true" ]]; then
  eval_flags+=(--args.resume)
else
  eval_flags+=(--args.no-resume)
fi
if [[ "$LOG_STAGE_GOAL_VECTORS" == "true" ]]; then
  eval_flags+=(--args.log-stage-goal-vectors)
else
  eval_flags+=(--args.no-log-stage-goal-vectors)
fi

"$LIBERO_PYTHON" ./examples/LIBERO/eval_files/eval_libero.py \
  --args.pretrained-path "$CKPT" \
  --args.host 127.0.0.1 --args.port "$PORT" \
  --args.task-suite-name "$TASK_SUITE_NAME" \
  --args.num-trials-per-task "$NUM_TRIALS" \
  --args.seed "$EVAL_SEED" \
  --args.max-tasks "$MAX_TASKS" \
  --args.num-ddim-steps "$NUM_DDIM_STEPS" \
  "${eval_flags[@]}" \
  --args.video-out-path "$EVAL_LOG_DIR" \
  --args.results-path "$EVAL_LOG_DIR/task_results.jsonl" \
  --args.episode-results-path "$EVAL_LOG_DIR/episode_results.jsonl" \
  --args.stage-rollout-path "$EVAL_LOG_DIR/predicted_stage_rollout.jsonl" \
  --args.start-episode "$START_EPISODE"

echo "=== eval finished; results in $EVAL_LOG_DIR ==="
