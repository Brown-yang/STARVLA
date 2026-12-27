#!/usr/bin/env bash
state="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$state/../../.." && pwd)"
src="$repo"
p="$repo/playground"
py="${STARVLA_PYTHON:-$(command -v python)}"
lp="$p/venvs/libero/bin/python"
exp="$src/examples/StageNormalizedVLA/experiments"
export PATH="$(dirname "$py"):$PATH" PYTHONPATH="$src:$state/../96a101a/test-deps" WANDB_MODE=offline NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export LIBERO_HOME="$p/ThirdParty/LIBERO" LIBERO_CONFIG_PATH="$p/LIBERO_CONFIG_96a101a"
