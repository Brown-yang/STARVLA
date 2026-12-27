#!/usr/bin/env bash
set -eu
source env.sh
exec 7>e7_followup/.score.lock
flock -n 7 || exit 1
export PYTHONPATH="$state/e7:$src/starVLA/model/modules/world_model:$PYTHONPATH" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false LATENT_THREADS=3
unset LATENT_RUN
nice -n 15 "$py" -u e7_followup/score.py
date -Is > e7_followup/scored
