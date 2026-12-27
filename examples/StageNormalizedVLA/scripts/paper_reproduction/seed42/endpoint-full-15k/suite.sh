#!/usr/bin/env bash
set -euo pipefail
state="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$state/../../.." && pwd)"
cd "$repo"
scripts="$PWD/examples/StageNormalizedVLA/scripts/paper_reproduction"
exp=examples/StageNormalizedVLA/experiments
py="${STARVLA_PYTHON:-$(command -v python)}"
export PATH="$(dirname "$py"):$PATH" PYTHONPATH="$PWD:$state/../96a101a/test-deps"
export NO_ALBUMENTATIONS_UPDATE=1 WANDB_MODE=offline CUDA_VISIBLE_DEVICES=0 GPU_ID=0 STARVLA_DIR="$PWD"
export STARVLA_PYTHON="$py" LIBERO_PYTHON="$repo/playground/venvs/libero/bin/python" LIBERO_HOME="$repo/playground/ThirdParty/LIBERO"
export LIBERO_CONFIG_DIR="$repo/playground/LIBERO_CONFIG_96a101a" EVAL_SEED=7 SAVE_VIDEOS=1 PORT=16711 MAX_TASKS=-1 RESUME=true
models="$repo/playground/Pretrained_models"
data="$repo/playground/Datasets/LEROBOT_LIBERO_DATA"
suite="$1"
seed=42
steps=15000
variant="$2"
[[ "$variant" == endpoint || "$variant" == full ]] || exit 2
name="${suite}_${variant}_s42"
tag=fixed-h8-15k
case "$suite" in
  libero_10|libero_goal|rlbench_contact_rich) run="$repo/playground/Checkpoints/paper-15k-1b7e827";;
  libero_object|libero_spatial) run="$repo/playground/Checkpoints/$tag";;
  *) exit 2;;
esac
export TASK_SUITE_NAME="$suite"
bc="$run/${suite}_bc_s42/final_model/pytorch_model.pt"
ckpt="$run/$name/final_model/pytorch_model.pt"
common=(--seed "$seed" --run-root "$run" --steps "$steps" --batch-size 4 --num-processes 1 --vlm "$models/Qwen2.5-VL-3B-Instruct" --data-root "$data")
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

verify() { "$py" "$state/verify.py" "$variant" "$suite" "$run" "$@"; }
if [[ "$suite" == libero_spatial || "$suite" == libero_object ]]; then
    if [[ "${3:-}" == plan ]]; then
        "$py" "$exp/train_paper.py" "$suite" "$variant" "${common[@]}" --bc-checkpoint "$bc" --print-command
        exit
    fi
    if [[ "${3:-}" == train-only ]]; then
        verify bc
        "$py" "$exp/train_paper.py" "$suite" "$variant" "${common[@]}" --bc-checkpoint "$bc" --check-assets
        train "$name" "$variant" --bc-checkpoint "$bc"
        verify model
        exit 0
    fi
    # The outer evaluator visits Spatial Full before Object Endpoint.
    # Drain the earlier trained Object Endpoint first, then reuse its validated result.
    if [[ "$suite/$variant" == libero_spatial/full && ! -s "$state/libero_object-endpoint-test.json" ]]; then
        echo "$(date -Is) checking Object Endpoint first" >> "$state/queue.log"
        if bash "$state/suite.sh" libero_object endpoint >> "$state/libero_object-endpoint.log" 2>&1; then
            echo "$(date -Is) verified Object Endpoint" >> "$state/queue.log"
        else
            echo "$(date -Is) Object Endpoint attempt failed, original queue will retry" >> "$state/queue.log"
        fi
    fi
    bash "$state/../parallel-15k/wait.sh" "$name"
fi
verify model
start=10
count=40
if [[ "$suite" == rlbench_contact_rich ]]; then count=20; fi
out="$repo/playground/evaluations/endpoint-full-15k/$name/test"
if [[ "$variant" == endpoint && ( "$suite" == libero_10 || "$suite" == libero_goal ) ]]; then
    out="$repo/playground/evaluations/paper-15k-1b7e827/$name/test"
    echo "$(date -Is) reuse $out"
elif [[ "${3:-}" == plan ]]; then
    echo "$name $out start=$start count=$count"
    exit
elif [[ -f "$state/$suite-$variant-test.json" ]] && verify test "$out" "$start" "$count"; then
    exit 0
elif [[ "$suite" == rlbench_contact_rich ]]; then
    rlbench_eval "$ckpt" "$out" "$start" "$count" 200
else
    CKPT="$ckpt" EVAL_LOG_DIR="$out" START_EPISODE="$start" NUM_TRIALS="$count" bash examples/StageNormalizedVLA/scripts/run_libero_eval.sh
fi
verify test "$out" "$start" "$count"
