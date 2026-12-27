#!/usr/bin/env bash
set -eu
source env.sh
export PYTHONPATH="$LIBERO_HOME:$PYTHONPATH" MUJOCO_GL=glx PYOPENGL_PLATFORM=glx LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1
exec nice -n 12 xvfb-run -a -s '-screen 0 1024x768x24 +extension GLX' "$lp" -u e7/probe.py "$@"
