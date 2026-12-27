#!/usr/bin/env bash
set -eu
source env.sh
for s in libero_goal libero_10; do
 for a in neither reward_only prox_only uniform coarse; do
   echo "$(date -Is) $s $a"
   "$py" e4/train.py "$s" "$a" --print-command >"e4/$s-$a.cmd"
   "$py" e4/train.py "$s" "$a" --check-assets >"e4/$s-$a.assets"
 done
done
date -Is > e4/ready
