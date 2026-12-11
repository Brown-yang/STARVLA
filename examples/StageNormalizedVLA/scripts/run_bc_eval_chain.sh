#!/usr/bin/env bash
# Resumable, verified three-seed evaluation chain for the published GR00T BC.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"

CKPT="${CKPT:-playground/Pretrained_models/Qwen2.5-VL-GR00T-LIBERO-4in1/checkpoints/steps_30000_pytorch_model.pt}"
ACTIVE_SEED42_SESSION="${ACTIVE_SEED42_SESSION:-libero_bc_seed42}"
POLL_SECONDS="${POLL_SECONDS:-30}"
PORT="${PORT:-6712}"
LOG_DIR="${LOG_DIR:-playground/Logs}"
RUN_DIR="$(echo "$CKPT" | awk -F'/checkpoints/' '{print $1}')"
CKPT_NAME="$(basename "$CKPT" .pt)"

mkdir -p "$LOG_DIR"

grid_complete() {
  local seed="$1"
  local path="$RUN_DIR/results/libero_goal/$CKPT_NAME/seed_${seed}/episode_results.jsonl"
  /home/wy2025030152/.conda/envs/starVLA/bin/python - "$path" "$seed" "$CKPT" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

path = Path(sys.argv[1])
seed = int(sys.argv[2])
checkpoint = sys.argv[3]
rows = []
if path.exists():
    for line in path.read_text(errors="ignore").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            row.get("event") == "episode_result"
            and int(row.get("seed", -1)) == seed
            and row.get("checkpoint") == checkpoint
        ):
            rows.append(row)
keys = {(int(row["task_id"]), int(row["episode_index"])) for row in rows}
counts = Counter(task for task, _ in keys)
raise SystemExit(0 if len(rows) == len(keys) == 500 and counts == Counter({task: 50 for task in range(10)}) else 1)
PY
}

echo "[$(date -Is)] waiting for active seed-42 session"
while tmux has-session -t "$ACTIVE_SEED42_SESSION" 2>/dev/null; do
  sleep "$POLL_SECONDS"
done

for seed in 42 43 44; do
  if grid_complete "$seed"; then
    echo "[$(date -Is)] BC seed $seed already verified; skipping"
    continue
  fi
  echo "[$(date -Is)] running/resuming BC seed $seed"
  env \
    CKPT="$CKPT" \
    NUM_TRIALS=50 \
    MAX_TASKS=-1 \
    SEED="$seed" \
    PORT="$PORT" \
    GPU_ID=0 \
    bash examples/StageNormalizedVLA/scripts/run_libero_eval.sh \
    >> "$LOG_DIR/libero_bc_seed${seed}.log" 2>&1
  if ! grid_complete "$seed"; then
    echo "[$(date -Is)] ERROR: BC seed $seed did not produce a valid 10x50 grid" >&2
    exit 1
  fi
  echo "[$(date -Is)] verified BC seed $seed"
done

echo "[$(date -Is)] all BC evaluation seeds verified"
