#!/usr/bin/env bash
# =============================================================================
# Stage-Normalized VLA — normalize a run's LIBERO eval logs into paper CSVs
# =============================================================================
# After scripts/../run_libero_eval.sh has written task_results.jsonl /
# episode_results.jsonl under a run's results/ dir, turn them into the
# paper-result CSV schema (examples/StageNormalizedVLA/results_schema/).
#
#   Usage:
#     EXP=stage_qwen25_full_spf_seed42 \
#     SUITE=libero_goal CKPT_NAME=steps_5000_pytorch_model \
#     bash examples/StageNormalizedVLA/scripts/analyze_results.sh
# =============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"
PY="${STARVLA_PYTHON:-/opt/miniconda/envs/VLA_JEPA/bin/python}"

EXP="${EXP:?set EXP to the training run_id, e.g. stage_qwen25_full_spf_seed42}"
SUITE="${SUITE:-libero_goal}"
CKPT_NAME="${CKPT_NAME:?set CKPT_NAME, e.g. steps_5000_pytorch_model}"
RUN_DIR="${RUN_DIR:-playground/Checkpoints/$EXP}"

EVAL_DIR="$RUN_DIR/results/$SUITE/${CKPT_NAME}.pt"
[ -d "$EVAL_DIR" ] || EVAL_DIR="$RUN_DIR/results/$SUITE/$CKPT_NAME"           # tolerate either layout
COHORT="seed${EVAL_SEED:-7}_from${START_EPISODE:-0}_video${SAVE_VIDEOS:-1}"
if [[ -d "$EVAL_DIR/$COHORT" ]]; then EVAL_DIR="$EVAL_DIR/$COHORT"; fi
EVAL_DIR="${EVAL_LOG_DIR:-$EVAL_DIR}"
TASK_JSONL="$EVAL_DIR/task_results.jsonl"
OUT_DIR="${OUT_DIR:-paper/results}"
mkdir -p "$OUT_DIR"

echo "=== analyzing $TASK_JSONL ==="
[ -f "$TASK_JSONL" ] || { echo "[ERROR] no task_results.jsonl at $EVAL_DIR"; exit 1; }

"$PY" examples/StageNormalizedVLA/experiments/analyze_eval_results.py \
  --kind libero \
  --input "$TASK_JSONL" \
  --output "$OUT_DIR/${EXP}_${SUITE}_${CKPT_NAME}_${COHORT}_libero_task_results.csv" \
  --experiment "$EXP"

# Optional: predicted-stage tracker agreement vs offline annotations, if present.
STAGE_ROLLOUT="$EVAL_DIR/predicted_stage_rollout.jsonl"
if [ -f "$STAGE_ROLLOUT" ]; then
  echo "=== stage-tracker rollout diagnostics present: $STAGE_ROLLOUT ==="
fi

echo "=== wrote $OUT_DIR/${EXP}_${SUITE}_${CKPT_NAME}_${COHORT}_libero_task_results.csv ==="
