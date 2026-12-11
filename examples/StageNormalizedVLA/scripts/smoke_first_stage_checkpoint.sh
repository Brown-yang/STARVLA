#!/usr/bin/env bash
# Validate the first formal paper checkpoint end to end instead of waiting for
# the full 100k run to discover a serving/config incompatibility. It supports
# both plain BC and stage-aware checkpoints.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"

RUN_ID="${RUN_ID:-qwen_gr00t_bc_baseline_seed42}"
RUN_ROOT_DIR="${RUN_ROOT_DIR:-playground/Checkpoints}"
STEP="${STEP:-5000}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-100000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-5000}"
FORMAL_RUNS="${FORMAL_RUNS:-24}"
EXPECT_STAGE_PREDICTIONS="${EXPECT_STAGE_PREDICTIONS:-false}"
PORT="${PORT:-6713}"
SMOKE_SEED="${SMOKE_SEED:-999}"
POLL_SECONDS="${POLL_SECONDS:-60}"
CHECKPOINT="$RUN_ROOT_DIR/$RUN_ID/checkpoints/steps_${STEP}_pytorch_model.pt"
TRAINER_STATE="$RUN_ROOT_DIR/$RUN_ID/checkpoints/steps_${STEP}_trainer_state.pt"
CONFIG="$RUN_ROOT_DIR/$RUN_ID/config.yaml"
SUMMARY="$RUN_ROOT_DIR/$RUN_ID/summary.jsonl"
BC_FOLLOWUP_SESSION="${BC_FOLLOWUP_SESSION:-libero_bc_followups}"
LOG="playground/Logs/${RUN_ID}_steps_${STEP}_eval_smoke.log"

echo "[$(date -Is)] waiting for checkpoint $CHECKPOINT"
checkpoint_committed() {
  [[ -s "$CHECKPOINT" && -s "$TRAINER_STATE" && -s "$CONFIG" && -s "$SUMMARY" ]] || return 1
  /home/wy2025030152/.conda/envs/starVLA/bin/python - "$SUMMARY" "$STEP" <<'PY'
import json
import sys
from pathlib import Path

summary = Path(sys.argv[1])
step = int(sys.argv[2])
for line in summary.read_text(errors="ignore").splitlines():
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        continue
    if int(row.get("steps", -1)) == step and row.get("event") is None:
        raise SystemExit(0)
raise SystemExit(1)
PY
}

while ! checkpoint_committed; do
  sleep "$POLL_SECONDS"
done

# Avoid adding a third active inference workload while the published BC
# three-seed evaluation is using the same GPU.
while tmux has-session -t "$BC_FOLLOWUP_SESSION" 2>/dev/null; do
  sleep "$POLL_SECONDS"
done

env \
  CKPT="$CHECKPOINT" \
  NUM_TRIALS=1 \
  MAX_TASKS=1 \
  SEED="$SMOKE_SEED" \
  PORT="$PORT" \
  GPU_ID=0 \
  bash examples/StageNormalizedVLA/scripts/run_libero_eval.sh \
  >> "$LOG" 2>&1

RESULT_DIR="$RUN_ROOT_DIR/$RUN_ID/results/libero_goal/steps_${STEP}_pytorch_model/seed_${SMOKE_SEED}"
/home/wy2025030152/.conda/envs/starVLA/bin/python - \
  "$RESULT_DIR" "$CHECKPOINT" "$TRAINER_STATE" \
  "$MAX_TRAIN_STEPS" "$SAVE_INTERVAL" "$FORMAL_RUNS" \
  "$EXPECT_STAGE_PREDICTIONS" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
checkpoint = Path(sys.argv[2])
trainer_state = Path(sys.argv[3])
max_train_steps = int(sys.argv[4])
save_interval = int(sys.argv[5])
formal_runs = int(sys.argv[6])
expect_stage_predictions = sys.argv[7].lower() in {"1", "true", "yes"}
episodes = [json.loads(line) for line in (root / "episode_results.jsonl").read_text().splitlines() if line.strip()]
episodes = [row for row in episodes if row.get("event") == "episode_result"]
stage_path = root / "predicted_stage_rollout.jsonl"
stages = [json.loads(line) for line in stage_path.read_text().splitlines() if line.strip()] if stage_path.exists() else []
stages = [row for row in stages if row.get("event") == "stage_prediction"]
if len(episodes) != 1:
    raise SystemExit(f"expected one smoke episode, found {len(episodes)}")
if expect_stage_predictions and not stages:
    raise SystemExit("stage checkpoint served actions but emitted no online stage predictions")
payload = {
    "status": "passed",
    "checkpoint": episodes[0].get("checkpoint"),
    "episode_success": bool(episodes[0].get("success")),
    "inference_calls": episodes[0].get("inference_calls"),
    "stage_predictions": len(stages),
    "predicted_stage_ids": sorted({int(row["predicted_stage_id"]) for row in stages}),
    "expected_stage_predictions": expect_stage_predictions,
    "model_checkpoint_bytes": checkpoint.stat().st_size,
    "trainer_state_bytes": trainer_state.stat().st_size,
    "formal_runs": formal_runs,
    "max_train_steps": max_train_steps,
    "save_interval": save_interval,
}
# The final paper matrix has eight methods x three independently trained seeds
# and currently saves every 5k through 100k. Include final-model copies in the
# conservative total.
checkpoints_per_run = max_train_steps // save_interval
payload["checkpoints_per_run"] = checkpoints_per_run
payload["projected_formal_matrix_checkpoint_bytes"] = (
    (payload["model_checkpoint_bytes"] + payload["trainer_state_bytes"])
    * checkpoints_per_run
    * formal_runs
    + payload["model_checkpoint_bytes"] * formal_runs
)
output = root / "smoke_verification.json"
output.write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload, indent=2))
PY

echo "[$(date -Is)] first paper-checkpoint smoke passed"
