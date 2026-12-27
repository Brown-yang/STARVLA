#!/usr/bin/env bash
set -eu
source env.sh
mkdir -p e3/speed
export PYTHONPATH="$state/e7:$src/starVLA/model/modules/world_model:$PYTHONPATH" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false LATENT_THREADS=2
for s in libero_goal libero_10; do
    export LATENT_RUN="${s}_endpoint_s42"
    nice -n 16 "$py" -u e3/speed_probe.py
done
date -Is > e3/speed.ready
