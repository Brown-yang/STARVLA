#!/usr/bin/env bash
set -euo pipefail
scripts="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$scripts/../../../.." && pwd)"
state="$repo/playground/Reproduction/1b7e827-5k"
extra=(libero_spatial libero_object)
suites=()
seeds=(44)
steps=5000
dry=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) dry=1 ;;
    --15k) seeds=(42 43); steps=15000 ;;
    libero_10|libero_goal|libero_spatial|libero_object|rlbench_contact_rich) suites+=("$arg") ;;
    *) echo "Usage: bash queue.sh [--dry-run] [--15k] [suite ...]" >&2; exit 2 ;;
  esac
done
replay=0
if (( steps == 15000 )); then
  if (( ! ${#suites[@]} )); then suites=("${extra[@]}"); fi
  for suite in "${suites[@]}"; do
    [[ "$suite" == libero_spatial || "$suite" == libero_object ]] || {
      echo "--15k is reserved for the two new suites" >&2; exit 2;
    }
  done
elif (( ! ${#suites[@]} )); then
  suites=(libero_10 libero_goal rlbench_contact_rich "${extra[@]}")
  replay=1
fi
if (( dry )); then
  for suite in "${suites[@]}"; do
    for seed in "${seeds[@]}"; do
      echo "$suite seed=$seed steps=$steps"
    done
  done
  if (( replay )); then echo "RLBench v2 historical replay if available"; fi
  exit 0
fi

# One lock across budgets: both queues use the same ports, annotations and GPU.
mkdir -p "$state"
py="${STARVLA_PYTHON:-$(command -v python)}"
exec 9>"$state/.queue.lock"
flock -n 9 || { echo "Another paper queue is running" >&2; exit 1; }
if (( steps == 15000 )); then state="$repo/playground/Reproduction/15k-extra"; fi
mkdir -p "$state"
echo "Queue log: $state/queue.log"
exec >>"$state/queue.log" 2>&1
echo "$(date -Is) start seeds=${seeds[*]} steps=$steps suites=${suites[*]}"
failed=0
for suite in "${suites[@]}"; do
  complete=1
  for seed in "${seeds[@]}"; do
    echo "$(date -Is) starting $suite seed $seed"
    if ! bash "$scripts/run_suite.sh" "$suite" "$seed" >> "$state/${suite}-s${seed}.log" 2>&1; then
      echo "$(date -Is) failure $suite seed $seed"
      failed=1
      complete=0
    fi
  done
  if (( complete )); then
    if ! PYTHONPATH="$repo" "$py" "$scripts/summarize.py" --suite "$suite" --steps "$steps" >> "$state/summary.log" 2>&1; then
      echo "$(date -Is) summary failed for $suite"
      failed=1
    fi
  fi
done
if (( ! replay )); then echo "$(date -Is) finished, failure_flag=$failed"; exit "$failed"; fi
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
