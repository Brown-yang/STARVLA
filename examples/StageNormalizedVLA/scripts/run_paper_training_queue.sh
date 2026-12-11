#!/usr/bin/env bash
# Run the final-paper Table 2/3 training and evaluation jobs sequentially.
#
# The published LIBERO-4in-1 checkpoint is retained only as an external
# diagnostic; it already contains LIBERO-Goal training and is not a valid
# initialization for the paper's BC row. This queue first trains formal BC on
# Goal from fresh GR00T action heads for three independent seeds, then
# initializes every stage-aware row from its seed-matched formal BC action
# head. Full SG-Prox freezes that seed-matched BC head as v_ref.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"

MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-100000}"
RUN_ROOT_DIR="${RUN_ROOT_DIR:-playground/Checkpoints}"
LOG_DIR="${LOG_DIR:-playground/Logs/paper_training_queue}"
TRAIN_SEEDS="${TRAIN_SEEDS:-42 43 44}"
EVAL_PORT="${EVAL_PORT:-6712}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-5}"
RETRY_DELAY_SECONDS="${RETRY_DELAY_SECONDS:-30}"

mkdir -p "$LOG_DIR"

checkpoint_committed() {
  local run_id="$1"
  local step="$2"
  local model="$RUN_ROOT_DIR/$run_id/checkpoints/steps_${step}_pytorch_model.pt"
  local state="$RUN_ROOT_DIR/$run_id/checkpoints/steps_${step}_trainer_state.pt"
  local summary="$RUN_ROOT_DIR/$run_id/summary.jsonl"
  [[ -s "$model" && -s "$state" && -s "$summary" ]] || return 1
  /home/wy2025030152/.conda/envs/starVLA/bin/python - "$summary" "$step" <<'PY'
import json
import sys
from pathlib import Path

step = int(sys.argv[2])
for line in Path(sys.argv[1]).read_text(errors="ignore").splitlines():
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        continue
    if int(row.get("steps", -1)) == step and row.get("event") is None:
        raise SystemExit(0)
raise SystemExit(1)
PY
}

evaluate_checkpoint() {
  local method="$1"
  local checkpoint="$2"
  local eval_seed="$3"
  local run_dir checkpoint_name eval_file
  run_dir="$(echo "$checkpoint" | awk -F'/checkpoints/' '{print $1}')"
  checkpoint_name="$(basename "$checkpoint" .pt)"

  echo "[$(date -Is)] evaluating $method independently-trained seed=$eval_seed"
  local attempt=1
  while ! env \
      CKPT="$checkpoint" NUM_TRIALS=50 MAX_TASKS=-1 SEED="$eval_seed" \
      PORT="$EVAL_PORT" GPU_ID=0 \
      bash examples/StageNormalizedVLA/scripts/run_libero_eval.sh \
      >> "$LOG_DIR/${method}_eval_seed${eval_seed}.log" 2>&1; do
    if (( attempt >= MAX_ATTEMPTS )); then
      echo "[$(date -Is)] ERROR: evaluation failed after $attempt attempts: $method seed=$eval_seed" >&2
      return 1
    fi
    echo "[$(date -Is)] evaluation attempt $attempt failed; resuming after ${RETRY_DELAY_SECONDS}s" \
      | tee -a "$LOG_DIR/${method}_eval_seed${eval_seed}.log"
    sleep "$RETRY_DELAY_SECONDS"
    ((attempt += 1))
  done

  eval_file="$run_dir/results/libero_goal/$checkpoint_name/seed_${eval_seed}/episode_results.jsonl"
  /home/wy2025030152/.conda/envs/starVLA/bin/python - "$eval_file" "$eval_seed" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

path = Path(sys.argv[1])
expected_seed = int(sys.argv[2])
rows = []
if path.exists():
    for line in path.read_text(errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("event") == "episode_result":
            rows.append(row)
keys = {(int(row["seed"]), int(row["task_id"]), int(row["episode_index"])) for row in rows}
counts = Counter(int(row["task_id"]) for row in rows)
if len(rows) != 500 or len(keys) != 500 or set(counts) != set(range(10)):
    raise SystemExit(f"incomplete evaluation {path}: rows={len(rows)}, unique={len(keys)}, tasks={dict(counts)}")
if any(seed != expected_seed for seed, _, _ in keys) or any(count != 50 for count in counts.values()):
    raise SystemExit(f"invalid evaluation grid {path}: seed={expected_seed}, tasks={dict(counts)}")
invalid_episode_seeds = []
for row in rows:
    expected_inference_seed = (
        expected_seed * 1_000_000
        + int(row["task_id"]) * 10_000
        + int(row["episode_index"]) * 100
    )
    if row.get("episode_inference_seed_base") != expected_inference_seed:
        invalid_episode_seeds.append(
            (int(row["task_id"]), int(row["episode_index"]), row.get("episode_inference_seed_base"))
        )
    if row.get("simulator_episode_seed") != expected_inference_seed:
        invalid_episode_seeds.append(
            (int(row["task_id"]), int(row["episode_index"]), row.get("simulator_episode_seed"))
        )
if invalid_episode_seeds:
    raise SystemExit(
        f"invalid deterministic episode seeds in {path}: {invalid_episode_seeds[:5]}"
    )
expected_protocol = {
    "use_ddim": True,
    "num_ddim_steps": 10,
    "action_ensemble": False,
    "action_ensemble_horizon": 3,
    "max_policy_steps": 300,
    "stabilization_steps": 10,
}
protocol_mismatches = [
    (int(row["task_id"]), int(row["episode_index"]), key, row.get(key), value)
    for row in rows
    for key, value in expected_protocol.items()
    if row.get(key) != value
]
if protocol_mismatches:
    raise SystemExit(f"invalid evaluation protocol in {path}: {protocol_mismatches[:5]}")
print(f"verified {path}: 10 tasks x 50 episodes")
PY
}

aggregate_method() {
  local method="$1"
  local train_seed run_id checkpoint checkpoint_name run_dir
  local -a aggregate_args=()
  for train_seed in $TRAIN_SEEDS; do
    run_id="${method}_seed${train_seed}"
    checkpoint="$RUN_ROOT_DIR/$run_id/checkpoints/steps_${MAX_TRAIN_STEPS}_pytorch_model.pt"
    run_dir="$(echo "$checkpoint" | awk -F'/checkpoints/' '{print $1}')"
    checkpoint_name="$(basename "$checkpoint" .pt)"
    aggregate_args+=(
      --input "$run_dir/results/libero_goal/$checkpoint_name/seed_${train_seed}/episode_results.jsonl"
    )
  done
  /home/wy2025030152/.conda/envs/starVLA/bin/python \
    examples/StageNormalizedVLA/experiments/aggregate_libero_bootstrap.py \
    "${aggregate_args[@]}" \
    --method "$method" \
    --output "paper/results/${method}_bootstrap.json" \
    > "$LOG_DIR/${method}_bootstrap.log" 2>&1
  echo "[$(date -Is)] aggregated $method -> paper/results/${method}_bootstrap.json"
}

# These are precisely the eight unique trained rows required by Tables 2/3.
# Ordering is semantically important: the first row creates the BC checkpoint
# consumed by all subsequent rows.
EXPERIMENTS=(
  qwen_gr00t_bc_baseline
  stage_condition_only
  fixed_horizon_wm
  stage_normalized_wm
  uniform_stage_source
  coarse_phase_source
  stage_flow_without_proximal
  stage_normalized_wm_full_spf
)

for experiment in "${EXPERIMENTS[@]}"; do
  for train_seed in $TRAIN_SEEDS; do
    run_id="${experiment}_seed${train_seed}"
    final_checkpoint="$RUN_ROOT_DIR/$run_id/checkpoints/steps_${MAX_TRAIN_STEPS}_pytorch_model.pt"
    formal_bc_run_id="qwen_gr00t_bc_baseline_seed${train_seed}"
    formal_bc_checkpoint="$RUN_ROOT_DIR/$formal_bc_run_id/checkpoints/steps_${MAX_TRAIN_STEPS}_pytorch_model.pt"
    if checkpoint_committed "$run_id" "$MAX_TRAIN_STEPS"; then
      echo "[$(date -Is)] already complete, skipping $experiment seed=$train_seed"
    else
      echo "[$(date -Is)] starting $experiment seed=$train_seed"
      train_attempt=1
      while ! env \
          RUN_ROOT_DIR="$RUN_ROOT_DIR" MAX_TRAIN_STEPS="$MAX_TRAIN_STEPS" \
          SEED="$train_seed" BC_RUN_ID="$formal_bc_run_id" \
          BC_CHECKPOINT="$formal_bc_checkpoint" \
          bash examples/StageNormalizedVLA/scripts/train_stage_vla.sh "$experiment" \
          >> "$LOG_DIR/${run_id}.log" 2>&1; do
        if (( train_attempt >= MAX_ATTEMPTS )); then
          echo "[$(date -Is)] ERROR: training failed after $train_attempt attempts: $experiment seed=$train_seed" >&2
          exit 1
        fi
        echo "[$(date -Is)] training attempt $train_attempt failed; resuming after ${RETRY_DELAY_SECONDS}s" \
          | tee -a "$LOG_DIR/${run_id}.log"
        sleep "$RETRY_DELAY_SECONDS"
        ((train_attempt += 1))
      done

      if ! checkpoint_committed "$run_id" "$MAX_TRAIN_STEPS"; then
        echo "[$(date -Is)] ERROR: $experiment seed=$train_seed exited without $final_checkpoint" >&2
        exit 1
      fi
      echo "[$(date -Is)] completed $experiment seed=$train_seed"
    fi
    evaluate_checkpoint "$experiment" "$final_checkpoint" "$train_seed"

    if [[ "$experiment" == "qwen_gr00t_bc_baseline" ]] && \
       ! checkpoint_committed "$formal_bc_run_id" "$MAX_TRAIN_STEPS"; then
      echo "[$(date -Is)] ERROR: formal BC did not commit $formal_bc_checkpoint" >&2
      exit 1
    fi
  done
  aggregate_method "$experiment"
done

# Figure 6 latent-separation diagnostic: compare the same bounded sampling
# protocol for Fixed-H and Stage-Normalized targets over all three seeds.
latent_inputs=()
for method in fixed_horizon_wm stage_normalized_wm; do
  for train_seed in $TRAIN_SEEDS; do
    latent_path="paper/raw_diagnostics/latent_transitions/${method}_seed${train_seed}.csv"
    if [[ ! -s "$latent_path" ]]; then
      echo "[$(date -Is)] ERROR: missing latent diagnostic artifact: $latent_path" >&2
      exit 1
    fi
    latent_inputs+=("$latent_path")
  done
done
/home/wy2025030152/.conda/envs/starVLA/bin/python \
  examples/StageNormalizedVLA/experiments/analyze_latent_quality.py \
  --input "${latent_inputs[@]}" \
  --output paper/results/latent_quality.csv

# Figure 6(c): use held-out control success at five committed checkpoints as
# the explicitly defined normalized training-progress metric.
env RUN_ROOT_DIR="$RUN_ROOT_DIR" TRAIN_SEEDS="$TRAIN_SEEDS" \
  bash examples/StageNormalizedVLA/scripts/evaluate_flow_stability_curve.sh

env RUN_ROOT_DIR="$RUN_ROOT_DIR" MAX_TRAIN_STEPS="$MAX_TRAIN_STEPS" \
  bash examples/StageNormalizedVLA/scripts/evaluate_qualitative_rollouts.sh

/home/wy2025030152/.conda/envs/starVLA/bin/python \
  examples/StageNormalizedVLA/experiments/build_final_paper_tables.py \
  --results-dir paper/results --output-dir paper/results \
  > "$LOG_DIR/build_final_paper_tables.log" 2>&1
echo "[$(date -Is)] wrote strict final Table 2/3 CSV artifacts"

echo "[$(date -Is)] all final-paper training and evaluation rows completed"
