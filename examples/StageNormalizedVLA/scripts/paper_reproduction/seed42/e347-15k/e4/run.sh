#!/usr/bin/env bash
set -euo pipefail
source env.sh
s=$1; v=$2
export STARVLA_DIR="$src" STARVLA_PYTHON="$py" LIBERO_PYTHON="$lp" LIBERO_CONFIG_DIR="$LIBERO_CONFIG_PATH" CUDA_VISIBLE_DEVICES=0 GPU_ID=0
name="${s}_${v}_s42"
run="$p/Checkpoints/e4-15k/$name"
ck="$run/final_model/pytorch_model.pt"
if [[ "${3:-}" == train-only ]]; then
  if [[ ! -s "$ck" ]]; then
    resume=()
    if compgen -G "$run/checkpoints/steps_*_trainer_state.pt" >/dev/null; then resume=(--resume); fi
    "$py" e4/train.py "$s" "$v" "${resume[@]}"
  fi
  "$py" e4/check.py "$s" "$v" model
  exit 0
fi
bash "$state/../parallel-15k/wait.sh" "$name"
"$py" e4/check.py "$s" "$v" model
if [[ ! -s "e4/$s-$v.result.json" ]]; then
  CKPT="$ck" EVAL_LOG_DIR="$p/evaluations/e4-15k/$name/test" TASK_SUITE_NAME="$s" START_EPISODE=10 NUM_TRIALS=40 MAX_TASKS=-1 EVAL_SEED=7 RESUME=true SAVE_VIDEOS=1 PORT=16711 bash "$src/examples/StageNormalizedVLA/scripts/run_libero_eval.sh"
fi
"$py" e4/check.py "$s" "$v" test
