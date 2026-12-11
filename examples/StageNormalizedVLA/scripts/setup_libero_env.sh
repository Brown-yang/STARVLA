#!/usr/bin/env bash
# Install the paper's LIBERO evaluator in an isolated Python 3.10 venv.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"

BASE_PYTHON="${BASE_PYTHON:-/home/wy2025030152/.conda/envs/starVLA/bin/python}"
LIBERO_HOME="${LIBERO_HOME:-$PROJECT_ROOT/playground/ThirdParty/LIBERO}"
LIBERO_VENV="${LIBERO_VENV:-$PROJECT_ROOT/playground/venvs/libero}"
LIBERO_CONFIG_DIR="${LIBERO_CONFIG_DIR:-$PROJECT_ROOT/playground/LIBERO_CONFIG}"

test -f "$LIBERO_HOME/setup.py" || {
  echo "[ERROR] LIBERO source is missing at $LIBERO_HOME" >&2
  exit 1
}

if [[ ! -x "$LIBERO_VENV/bin/python" ]]; then
  "$BASE_PYTHON" -m venv --system-site-packages "$LIBERO_VENV"
fi

"$LIBERO_VENV/bin/python" -m pip install --upgrade pip setuptools wheel
"$LIBERO_VENV/bin/python" -m pip install \
  -r examples/StageNormalizedVLA/libero_eval_requirements.txt
"$LIBERO_VENV/bin/python" -m pip install --no-deps -e "$LIBERO_HOME"

LIBERO_CONFIG_PATH="$LIBERO_CONFIG_DIR" \
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
PYTHONPATH="$PROJECT_ROOT:$LIBERO_HOME${PYTHONPATH:+:$PYTHONPATH}" \
"$LIBERO_VENV/bin/python" \
  examples/StageNormalizedVLA/experiments/smoke_libero_env.py \
  --libero-home "$LIBERO_HOME" \
  --config-dir "$LIBERO_CONFIG_DIR"
