#!/usr/bin/env bash
# Keep the resumable mirror download alive until its full HDF5 audit exists.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"

DOWNLOAD_SESSION="${DOWNLOAD_SESSION:-starvla_libero_goal_download}"
DOWNLOAD_LOG="${DOWNLOAD_LOG:-playground/Logs/downloads/libero_goal_official_curl.log}"
WATCH_LOG="${WATCH_LOG:-playground/Logs/downloads/libero_goal_official_watchdog.log}"
REPORT="${REPORT:-paper/results/runtime_gates/official_libero_goal_hdf5.json}"
POLL_SECONDS="${POLL_SECONDS:-120}"
mkdir -p "$(dirname "$DOWNLOAD_LOG")"

report_passed() {
  [[ -s "$REPORT" ]] || return 1
  /home/wy2025030152/.conda/envs/starVLA/bin/python - "$REPORT" <<'PY'
import json
import sys
from pathlib import Path

payload = json.loads(Path(sys.argv[1]).read_text())
raise SystemExit(
    0 if payload.get("status") == "passed"
    and payload.get("total_files") == 10
    and payload.get("total_demonstrations") == 500 else 1
)
PY
}

while true; do
  if report_passed; then
    echo "[$(date -Is)] verified official LIBERO-Goal report found; watchdog exiting" >> "$WATCH_LOG"
    exit 0
  fi
  if ! tmux has-session -t "$DOWNLOAD_SESSION" 2>/dev/null; then
    echo "[$(date -Is)] download session missing; restarting mirror download" >> "$WATCH_LOG"
    tmux new-session -d -s "$DOWNLOAD_SESSION" \
      "cd '$PROJECT_ROOT' && HF_ENDPOINT='https://hf-mirror.com' bash examples/StageNormalizedVLA/scripts/download_official_libero_goal.sh >> '$DOWNLOAD_LOG' 2>&1"
  fi
  sleep "$POLL_SECONDS"
done
