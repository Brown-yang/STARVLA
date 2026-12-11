#!/usr/bin/env bash
# Keep the delayed post-processing job alive across terminal disconnections.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"

SESSION="${DIAGNOSTIC_SESSION:-starvla_paper_diagnostics}"
LOG="${DIAGNOSTIC_LOG:-playground/Logs/paper_diagnostics/diagnostics.log}"
WATCH_LOG="${DIAGNOSTIC_WATCH_LOG:-playground/Logs/paper_diagnostics/watchdog.log}"
POLL_SECONDS="${POLL_SECONDS:-120}"
COMPLETION_TEXT="all runnable paper diagnostics completed"
mkdir -p "$(dirname "$LOG")"

while true; do
  if [[ -f "$LOG" ]] && grep -Fq "$COMPLETION_TEXT" "$LOG"; then
    echo "[$(date -Is)] diagnostic completion marker found; watchdog exiting" >> "$WATCH_LOG"
    exit 0
  fi
  if ! tmux list-sessions -F '#S' 2>/dev/null | grep -Fxq "$SESSION"; then
    echo "[$(date -Is)] diagnostic session missing; restarting" >> "$WATCH_LOG"
    tmux new-session -d -s "$SESSION" \
      "cd '$PROJECT_ROOT' && bash examples/StageNormalizedVLA/scripts/run_paper_diagnostics.sh >> '$LOG' 2>&1"
  fi
  sleep "$POLL_SECONDS"
done
