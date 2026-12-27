#!/usr/bin/env bash
set -euo pipefail
source env.sh
export PYTHONPATH="$LIBERO_HOME:$PYTHONPATH" MUJOCO_GL=glx PYOPENGL_PLATFORM=glx LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1
exec 7>e7_followup/.generate.lock
flock -n 7 || exit 1
tasks=(turn_on_the_stove push_the_plate_to_the_front_of_the_stove put_the_bowl_on_the_plate)
failure=0
for t in "${tasks[@]}"; do
 echo "$(date -Is) $t"
 if nice -n 15 xvfb-run -a -s '-screen 0 1024x768x24 +extension GLX' "$lp" -u e7_followup/probe.py 0 50 "$t" >>"e7_followup/$t.log" 2>&1; then
    date -Is > "e7_followup/$t/ready"
 else echo "$(date -Is) Failed $t";failure=1;fi
done
if [[ $failure == 0 ]];then date -Is >e7_followup/generated;fi
exit "$failure"
