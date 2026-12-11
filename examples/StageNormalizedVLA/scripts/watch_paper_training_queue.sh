#!/usr/bin/env bash
# Restart the resumable formal-paper queue if its tmux process disappears.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"

QUEUE_SESSION="${QUEUE_SESSION:-starvla_paper_train_queue}"
QUEUE_LOG="${QUEUE_LOG:-playground/Logs/paper_training_queue/queue_three_train_seeds.log}"
WATCH_LOG="${WATCH_LOG:-playground/Logs/paper_training_queue/watchdog.log}"
POLL_SECONDS="${POLL_SECONDS:-60}"
COMPLETION_TEXT="all final-paper training and evaluation rows completed"
mkdir -p "$(dirname "$QUEUE_LOG")"

while true; do
  if [[ -f "$QUEUE_LOG" ]] && grep -Fq "$COMPLETION_TEXT" "$QUEUE_LOG"; then
    echo "[$(date -Is)] formal queue completion marker found; watchdog exiting" >> "$WATCH_LOG"
    exit 0
  fi
  if ! tmux has-session -t "$QUEUE_SESSION" 2>/dev/null; then
    echo "[$(date -Is)] queue session missing; restarting resumable queue" >> "$WATCH_LOG"
    tmux new-session -d -s "$QUEUE_SESSION" \
      "cd '$PROJECT_ROOT' && bash examples/StageNormalizedVLA/scripts/run_paper_training_queue.sh >> '$QUEUE_LOG' 2>&1"
  fi
  sleep "$POLL_SECONDS"
done
