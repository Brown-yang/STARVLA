#!/usr/bin/env bash
set -euo pipefail
source ./env.sh
for s in libero_goal libero_10; do
 d="${s}_no_noops_1.0.0_lerobot"
 for a in uniform coarse; do
  args=()
  if [[ $a == uniform ]]; then args=(--num-stages 6); fi
  "$py" "$src/starVLA/dataloader/stage_annotations.py" --source "$a" --input "$p/Datasets/LEROBOT_LIBERO_DATA/$d/meta/episodes.jsonl" --dataset-name "$d" "${args[@]}" --output "$state/e4/$s-$a.jsonl"
 done
done
