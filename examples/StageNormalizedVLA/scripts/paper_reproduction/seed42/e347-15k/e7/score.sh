#!/usr/bin/env bash
set -eu
source env.sh
export PYTHONPATH="$src/starVLA/model/modules/world_model:$PYTHONPATH" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec nice -n 15 "$py" -u e7/score.py
