#!/usr/bin/env bash
set -euo pipefail
scripts="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$scripts/../../../.." && pwd)"
state="$repo/playground/Reproduction/96a101a"
cd "${STARVLA_SOURCE:-$repo}"
export PYTHONPATH="$PWD:$state/test-deps" NO_ALBUMENTATIONS_UPDATE=1 WANDB_MODE=offline CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
py="${STARVLA_PYTHON:-$(command -v python)}"
exp=examples/StageNormalizedVLA/experiments
models="$repo/playground/Pretrained_models"
suite="${1:?suite required}"
seed="${2:?seed required}"
extra=0
case "$suite" in
  libero_spatial|libero_object) extra=1 ;;
esac
steps=5000
tag=paper-5k-1b7e827
if [[ "${EVAL_ONLY:-0}" == 1 && "$suite" == rlbench_contact_rich && "$seed" =~ ^(42|43)$ ]]; then
  tag=paper-15k-1b7e827
  steps=15000
elif (( extra )) && [[ "$seed" =~ ^(42|43)$ ]]; then
  tag=paper-15k-extra
  steps=15000
elif [[ "$seed" != 44 ]]; then
  echo "Use seed 44 for 5k training or 42/43 for Spatial, Object and historical RLBench replay" >&2
  exit 2
fi
run="$repo/playground/Checkpoints/$tag"
eval_root="$repo/playground/evaluations/$tag"
horizons=(4 8 16 32)
case "$suite" in
  libero_goal|libero_10|libero_spatial|libero_object) data="$repo/playground/Datasets/LEROBOT_LIBERO_DATA" ;;
  rlbench_contact_rich) data="$repo/playground/Datasets/LEROBOT_RLBENCH_DATA" ;;
  *) exit 2 ;;
esac
if (( extra )); then
  "$py" "$scripts/prepare_libero.py" --data-root "$data" --suite "$suite"
  export MAX_TASKS=-1 STARVLA_DIR="$PWD"
fi
common=(--seed "$seed" --run-root "$run" --steps "$steps" --batch-size 4 --num-processes 1 --vlm "$models/Qwen2.5-VL-3B-Instruct" --data-root "$data")
annotate() {
  local ds="$1" camera="$2" i
  [[ -s "$ds/meta/stage_annotations.jsonl" ]] && return 0
  local -a stages=() mapping=() labels=(approach contact grasp manipulate transfer release)
  for i in "${!labels[@]}"; do
    stages+=(--stage-name "${labels[$i]}")
    mapping+=(--stage-map "${labels[$i]}=$i")
  done
  "$py" "$exp/build_stage_annotation_manifest.py" --dataset-root "$ds" --video-key "$camera" --output "$ds/meta/stage_video_manifest.jsonl"
  "$py" starVLA/dataloader/video_llm_stage_annotator.py --manifest "$ds/meta/stage_video_manifest.jsonl" --model "$models/Qwen3-VL-4B-Instruct" --dataset-name "$(basename "$ds")" "${stages[@]}" --resume --output "$ds/meta/stage_raw.jsonl"
  "$py" starVLA/dataloader/stage_annotations.py --input "$ds/meta/stage_raw.jsonl" --dataset-name "$(basename "$ds")" "${mapping[@]}" --confidence-threshold 0.2 --merge-short-stages 2 --smooth-label-flips 1 --output "$ds/meta/stage_annotations.jsonl"
}
train() {
  local name="$1" variant="$2"
  shift 2
  if [[ ! -s "$run/$name/final_model/pytorch_model.pt" ]]; then
    local -a resume=()
    if compgen -G "$run/$name/checkpoints/steps_*_trainer_state.pt" >/dev/null; then resume+=(--resume); fi
    echo "$(date -Is) training $name, max_steps=$steps"
    "$py" "$exp/train_paper.py" "$suite" "$variant" "${common[@]}" "${resume[@]}" "$@"
  fi
}
if [[ "$suite" == rlbench_contact_rich ]]; then
  eval_root="$eval_root/rlbench-v2"
  mkdir -p "$eval_root"
fi
if [[ "${EVAL_ONLY:-0}" == 1 ]]; then
  [[ "$suite" == rlbench_contact_rich ]] || exit 2
  for variant in fixed_h4 fixed_h8 fixed_h16 fixed_h32 endpoint; do
    test -s "$run/${suite}_${variant}_s${seed}/final_model/pytorch_model.pt"
  done
  echo "Using saved checkpoints for RLBench seed $seed"
else
  if [[ "$suite" == rlbench_contact_rich ]]; then
    "$py" "$exp/prepare_rlbench_lerobot.py" --data-root "$data"
  fi
  "$py" "$exp/train_paper.py" "$suite" bc "${common[@]}" --check-assets
  if [[ "$suite" == libero_10 ]]; then
    bc="${LONG_BC:-$repo/playground/Checkpoints/paper-15k-1b7e827/libero_10_bc_s44/checkpoints/steps_5000_pytorch_model.pt}"
    test -s "$bc"
    echo "Shared Long BC from the saved 5000-step checkpoint: $bc"
  else
    train "${suite}_bc_s${seed}" bc
    bc="$run/${suite}_bc_s${seed}/final_model/pytorch_model.pt"
  fi
  if [[ "$suite" == rlbench_contact_rich ]]; then
    for ds in "$data"/rlbench_*; do annotate "$ds" observation.images.front; done
  else
    annotate "$data/${suite}_no_noops_1.0.0_lerobot" observation.images.image
  fi
  "$py" "$exp/train_paper.py" "$suite" fixed --horizon 8 --bc-checkpoint "$bc" "${common[@]}" --check-assets
  if (( extra )); then
    "$py" "$scripts/e1_stages.py" --suite "$suite"
    "$py" "$exp/train_paper.py" "$suite" full --bc-checkpoint "$bc" "${common[@]}" --check-assets
  fi
  order=("${horizons[@]}")
  if [[ "$suite" == libero_10 ]]; then order=(8 4 16 32); fi
  for h in "${order[@]}"; do
    train "${suite}_fixed_h${h}_s${seed}" fixed --horizon "$h" --bc-checkpoint "$bc"
  done
  for variant in endpoint full; do
    train "${suite}_${variant}_s${seed}" "$variant" --bc-checkpoint "$bc"
  done

fi

export STARVLA_PYTHON="$py" LIBERO_PYTHON="$repo/playground/venvs/libero/bin/python" LIBERO_HOME="$repo/playground/ThirdParty/LIBERO"
export LIBERO_CONFIG_DIR="$repo/playground/LIBERO_CONFIG_96a101a" TASK_SUITE_NAME="$suite" EVAL_SEED=7 SAVE_VIDEOS=1 PORT=16711
rlbench_eval() (
  local ckpt="$1" out="$2" start="$3" episodes="$4" steps="${5:-200}"
  mkdir -p "$out"
  "$py" -m deployment.model_server.server_policy --ckpt_path "$ckpt" --port 16712 --device cuda --use_bf16 > "$out/policy_server.log" 2>&1 &
  local server=$!
  trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
  local ready=0
  for attempt in $(seq 1 120); do
    kill -0 "$server" || { tail -30 "$out/policy_server.log"; exit 1; }
    if "$py" -c 'import socket; socket.create_connection(("127.0.0.1", 16712), timeout=1).close()' 2>/dev/null; then ready=1; break; fi
    sleep 5
  done
  [[ "$ready" -eq 1 ]]
  export COPPELIASIM_ROOT="$repo/playground/ThirdParty/CoppeliaSim-4.1.0"
  export LD_LIBRARY_PATH="$COPPELIASIM_ROOT:${LD_LIBRARY_PATH:-}"
  export QT_PLUGIN_PATH="$COPPELIASIM_ROOT" QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT/platforms"
  LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2 xvfb-run -a -s '-screen 0 1280x1024x24 +extension GLX' "$repo/playground/venvs/rlbench-96a101a/bin/python" -m examples.StageNormalizedVLA.experiments.eval_rlbench --port 16712 --seed 7 --start-episode "$start" --episodes "$episodes" --max-steps "$steps" --tasks plug_charger_in_power_supply stack_blocks --output "$out"
)
evaluate() {
  local name="$1" split="$2" start="$3" count="$4"
  if [[ "$suite" == rlbench_contact_rich ]]; then
    rlbench_eval "$run/$name/final_model/pytorch_model.pt" "$eval_root/$name/$split" "$start" "$count" "${5:-200}"
  else
    CKPT="$run/$name/final_model/pytorch_model.pt" EVAL_LOG_DIR="$eval_root/$name/$split" START_EPISODE="$start" NUM_TRIALS="$count" bash examples/StageNormalizedVLA/scripts/run_libero_eval.sh
  fi
}
if [[ "$suite" == rlbench_contact_rich ]]; then
  evaluate "${suite}_endpoint_s${seed}" smoke 0 1 2
fi
for h in "${horizons[@]}"; do evaluate "${suite}_fixed_h${h}_s${seed}" val 0 10; done
best_h=$("$py" - "$eval_root" "$suite" "$seed" "$run" "${horizons[@]}" <<'PY'
import json, sys
from pathlib import Path
root, suite, seed, runs, *horizons = sys.argv[1:]
def successes(h):
    folder = Path(root) / f"{suite}_fixed_h{h}_s{seed}" / "val"
    if suite == "rlbench_contact_rich":
        rows = json.loads((folder / "task_results.json").read_text())
        if len(rows) != 2 or any(row["eval_episodes"] != 10 for row in rows):
            raise ValueError(f"Incomplete validation: {folder}")
        return sum(row["successes"] for row in rows)
    rows = [json.loads(line) for line in (folder / "episode_results.jsonl").read_text().splitlines()]
    if len(rows) != 100:
        raise ValueError(f"Incomplete validation: {folder}")
    return sum(row["success"] for row in rows)
if suite in ("libero_spatial", "libero_object"):
    from examples.StageNormalizedVLA.scripts.paper_reproduction.libero_extra import validation
    scores = validation(Path(root), Path(runs), suite, int(seed))
else:
    scores = {int(h): successes(h) for h in horizons}
if suite == "rlbench_contact_rich":
    from examples.StageNormalizedVLA.experiments.compare_rollouts import load_episodes, paired_rows
    reference = None
    for h in scores:
        data = load_episodes(Path(root) / f"{suite}_fixed_h{h}_s{seed}" / "val")
        if len(data) != 20 or {key[-1] for key in data} != set(range(10)):
            raise ValueError("Unexpected validation resets")
        if reference is None:
            reference = data
        list(paired_rows(reference, data))
best = max(scores, key=scores.get)
plan = dict(max_train_steps=15000 if seed in ("42","43") else 5000, suite=suite, training_seed=int(seed), evaluation_seed=7, validation_successes=scores,
            selected_h=best, test_reset_ids=list(range(10,30 if suite=="rlbench_contact_rich" else 50)))
path = Path(root) / f"{suite}_s{seed}_selection.json"
if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(plan)):
    raise ValueError(f"Selection changed: {path}")
path.write_text(json.dumps(plan, indent=2)+"\n")
print(best)
PY
)
echo "$suite seed=$seed selected H=$best_h"
fixed="${suite}_fixed_h${best_h}_s${seed}"
endpoint="${suite}_endpoint_s${seed}"
count=40
task=0
if [[ "$suite" == rlbench_contact_rich ]]; then count=20; task=plug_charger_in_power_supply; fi
evaluate "$fixed" test 10 "$count"
evaluate "$endpoint" test 10 "$count"
if (( extra )); then evaluate "${suite}_full_s${seed}" test 10 "$count"; fi
"$py" "$exp/compare_rollouts.py" --fixed "$eval_root/$fixed/test" --endpoint "$eval_root/$endpoint/test" --task "$task" --episode 10 --figure "$eval_root/${suite}_s${seed}_reset10.png" > "$eval_root/${suite}_s${seed}_paired.csv.tmp"
mv "$eval_root/${suite}_s${seed}_paired.csv.tmp" "$eval_root/${suite}_s${seed}_paired.csv"
