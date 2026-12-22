#!/usr/bin/env bash
set -euo pipefail
scripts="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$scripts/../../../.." && pwd)"
state="$repo/playground/Reproduction/1b7e827-5k"
mkdir -p "$state"
py="${STARVLA_PYTHON:-$(command -v python)}"
exec 9>"$state/.queue.lock"
flock -n 9 || exit 1
exec >>"$state/queue.log" 2>&1
echo "$(date -Is) start seed=44 steps=5000"
failed=0
for suite in libero_10 libero_goal rlbench_contact_rich; do
  echo "$(date -Is) starting $suite seed 44"
  if ! bash "$scripts/run_suite.sh" "$suite" 44 >> "$state/${suite}-s44.log" 2>&1; then
    echo "$(date -Is) failure $suite seed 44"
    failed=1
  elif ! PYTHONPATH="$repo" "$py" "$scripts/summarize.py" >> "$state/summary.log" 2>&1; then
    echo "$(date -Is) summary failed for $suite"
    failed=1
  fi
done
# Preserve the original 15k evaluations separately from the new 5k results.
for seed in 42 43; do
  if [[ ! -d "$repo/playground/Checkpoints/paper-15k-1b7e827/rlbench_contact_rich_endpoint_s${seed}" ]]; then
    echo "No historical RLBench seed $seed checkpoint directory, skipping replay"
    continue
  fi
  echo "$(date -Is) RLBench evaluation only, previous 15k seed $seed"
  if ! EVAL_ONLY=1 bash "$scripts/run_suite.sh" rlbench_contact_rich "$seed" >> "$state/15k-rlbench-v2-s${seed}.log" 2>&1; then
    echo "$(date -Is) failure RLBench seed $seed"
    failed=1
  fi
done
echo "$(date -Is) finished, failure_flag=$failed"
exit "$failed"
