#!/usr/bin/env bash
# =============================================================================
# Stage-Normalized VLA — unified training dispatcher
# =============================================================================
# One entry point for every training variant in the paper reproduction
# (current_idea_stage_normalized_vla.md). Each variant = the SAME runnable
# Qwen2.5 published-BC config + a small set of overrides + a unique run_id.
# Everything is initialised from the published Qwen2.5 GR00T LIBERO BC action
# head, so all variants share one backbone / init (fair controlled comparison).
#
#   Usage:   bash examples/StageNormalizedVLA/scripts/train_stage_vla.sh <experiment>
#   List:    bash examples/StageNormalizedVLA/scripts/train_stage_vla.sh --list
#
# Overridable env: RUN_ROOT_DIR, MAX_TRAIN_STEPS, SAVE_INTERVAL, LOGGING_FREQUENCY.
#
# All runs are resumable: re-running the same experiment reloads the latest
# checkpoint + optimizer/scheduler state (trainer.is_resume=true).
#
# NOTE on benchmarks: only LIBERO is runnable on this machine. CALVIN (no data/
# sim) and RLBench (data but no PyRep/CoppeliaSim) cannot be evaluated here.
# =============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"

CONFIG="examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_libero_qwen25_published_bc.yaml"
ACCELERATE_BIN="${ACCELERATE_BIN:-/home/wy2025030152/.conda/envs/starVLA/bin/accelerate}"
ANNOTATIONS="${ANNOTATIONS:-$PROJECT_ROOT/playground/StageAnnotations/libero_goal_videollm_canonical.jsonl}"
UNIFORM_ANN="${UNIFORM_ANN:-$PROJECT_ROOT/playground/StageAnnotations/libero_goal_uniform.jsonl}"
COARSE_ANN="${COARSE_ANN:-$PROJECT_ROOT/playground/StageAnnotations/libero_goal_coarse.jsonl}"

RUN_ROOT_DIR="${RUN_ROOT_DIR:-playground/Checkpoints}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-100000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-5000}"
LOGGING_FREQUENCY="${LOGGING_FREQUENCY:-10}"
SEED="${SEED:-42}"
BC_RUN_ID="${BC_RUN_ID:-qwen_gr00t_bc_baseline_seed${SEED}}"
BC_CHECKPOINT="${BC_CHECKPOINT:-$RUN_ROOT_DIR/$BC_RUN_ID/checkpoints/steps_${MAX_TRAIN_STEPS}_pytorch_model.pt}"

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-16}"
export CUDA_HOME="${CUDA_HOME:-/home/wy2025030152/.conda/envs/starVLA}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/starvla_triton_cache}"
mkdir -p "$TRITON_CACHE_DIR"

EXPERIMENTS=(
  qwen_gr00t_bc_baseline            # No stage WM at all (framework=QwenGR00T). RQ1/RQ4 baseline.
  stage_condition_only              # Action-side stage-LABEL token, no target loss. "is it just conditioning?"
  fixed_horizon_wm                  # Fixed-H latent target z_{t+H} (VLA-JEPA-style). RQ1 main contrast.
  stage_normalized_wm               # Main contribution 1: stage-completion target, no SPF.
  uniform_stage_source              # RQ6 stage-source ablation: equal partitions.
  coarse_phase_source               # RQ6 stage-source ablation: move/interact/release.
  stage_normalized_wm_full_spf      # FULL method (contrib 1+2): stage target + reward-weighted proximal flow.
  stage_flow_without_proximal       # RQ5: SPF reward weighting but proximal_weight=0 (stability ablation).
  stage_tracker_current_only        # Tracker history ablation: only current latent (no temporal history).
  confidence_filter_02              # Annotation-noise sensitivity: keep conf>=0.2.
  confidence_filter_05              # Annotation-noise sensitivity: keep conf>=0.5.
  spf_beta_05                       # SPF reward-temperature sweep beta=0.5.
  spf_beta_20                       # SPF reward-temperature sweep beta=2.0.
  spf_prox_001                      # SPF proximal sweep lambda=0.01.
  spf_prox_010                      # SPF proximal sweep lambda=0.10.
)

if [[ "${1:-}" == "--list" || "${1:-}" == "" ]]; then
  echo "Available experiments:"; for e in "${EXPERIMENTS[@]}"; do echo "  - $e"; done
  echo; echo "Usage: bash $0 <experiment>"; exit 0
fi
EXP="$1"
RUN_ID="${RUN_ID:-${EXP}_seed${SEED}}"
LATENT_ARTIFACT_DIR="${LATENT_ARTIFACT_DIR:-paper/raw_diagnostics/latent_transitions}"

# Common overrides applied to every run (resumable, fixed schedule, real annotations).
COMMON=(
  --run_id "$RUN_ID"
  --run_root_dir "$RUN_ROOT_DIR"
  --seed "$SEED"
  --trainer.is_resume true
  --trainer.max_train_steps "$MAX_TRAIN_STEPS"
  --trainer.save_interval "$SAVE_INTERVAL"
  --trainer.logging_frequency "$LOGGING_FREQUENCY"
  --trainer.save_final_checkpoint true
  --datasets.vla_data.stage_annotations.path "$ANNOTATIONS"
)

# Per-experiment overrides (mirror experiments/ablation_manifest.yaml, adapted to
# the runnable qwen25 config). SPF runs keep stage_flow_optimization on; the rest
# turn it off so the world-model target is studied in isolation.
case "$EXP" in
  qwen_gr00t_bc_baseline)
    # The paper BC row is trained on LIBERO-Goal.  Do not initialize it from
    # the published LIBERO-4in-1 checkpoint, which already solves this suite.
    OV=( --framework.name QwenGR00T
         --framework.stage_flow_optimization.enabled false
         --trainer.pretrained_checkpoint null
         --trainer.reload_modules null ) ;;
  stage_condition_only)
    OV=( --framework.stage_world_model.loss_weight 0.0
         --framework.stage_world_model.dynamics_loss_weight 0.0
         --framework.stage_world_model.stage_tracker_loss_weight 0.05
         --framework.stage_world_model.condition_mode stage_label
         --framework.stage_flow_optimization.enabled false ) ;;
  fixed_horizon_wm)
    OV=( --framework.stage_world_model.target_mode fixed_horizon
         --framework.stage_world_model.use_stage_condition false
         --framework.stage_world_model.loss_weight 0.1
         --framework.stage_world_model.dynamics_loss_weight 0.0
         --framework.stage_world_model.stage_tracker_loss_weight 0.0
         --framework.stage_world_model.latent_artifact_path "$LATENT_ARTIFACT_DIR/${RUN_ID}.csv"
         --framework.stage_world_model.latent_artifact_interval 1000
         --framework.stage_world_model.latent_artifact_max_rows 512
         --framework.stage_flow_optimization.enabled false
         --datasets.vla_data.fixed_horizon_target.horizon 8
         --datasets.vla_data.fixed_horizon_target.include_target_image true ) ;;
  stage_normalized_wm)
    OV=( --framework.stage_world_model.loss_weight 0.1
         --framework.stage_world_model.dynamics_loss_weight 0.0
         --framework.stage_world_model.stage_tracker_loss_weight 0.05
         --framework.stage_world_model.latent_artifact_path "$LATENT_ARTIFACT_DIR/${RUN_ID}.csv"
         --framework.stage_world_model.latent_artifact_interval 1000
         --framework.stage_world_model.latent_artifact_max_rows 512
         --framework.stage_flow_optimization.enabled false ) ;;
  uniform_stage_source)
    OV=( --framework.stage_world_model.loss_weight 0.1
         --framework.stage_world_model.dynamics_loss_weight 0.0
         --framework.stage_world_model.stage_tracker_loss_weight 0.05
         --framework.stage_flow_optimization.enabled false
         --datasets.vla_data.stage_annotations.path "$UNIFORM_ANN" ) ;;
  coarse_phase_source)
    OV=( --framework.stage_world_model.loss_weight 0.1
         --framework.stage_world_model.dynamics_loss_weight 0.0
         --framework.stage_world_model.stage_tracker_loss_weight 0.05
         --framework.stage_flow_optimization.enabled false
         --datasets.vla_data.stage_annotations.path "$COARSE_ANN" ) ;;
  stage_normalized_wm_full_spf)
    OV=( --framework.stage_world_model.loss_weight 0.1
         --framework.stage_world_model.stage_tracker_loss_weight 0.05
         --framework.stage_world_model.dynamics_loss_weight 0.1
         --framework.stage_flow_optimization.enabled true
         --framework.stage_flow_optimization.reward_weighting true
         --framework.stage_flow_optimization.proximal_weight 0.05
         --trainer.pretrained_checkpoint "$BC_CHECKPOINT"
         --trainer.reload_modules action_model
         --datasets.vla_data.fixed_horizon_target.include_target_image true ) ;;
  stage_flow_without_proximal)
    OV=( --framework.stage_flow_optimization.enabled true
         --framework.stage_flow_optimization.reward_weighting true
         --framework.stage_flow_optimization.proximal_weight 0.0
         --framework.stage_world_model.dynamics_loss_weight 0.1
         --trainer.pretrained_checkpoint "$BC_CHECKPOINT"
         --trainer.reload_modules action_model
         --datasets.vla_data.fixed_horizon_target.include_target_image true ) ;;
  stage_tracker_current_only)
    OV=( --framework.stage_world_model.loss_weight 0.1
         --framework.stage_world_model.stage_tracker_loss_weight 0.05
         --framework.stage_flow_optimization.enabled false
         --framework.stage_world_model.tracker_history_length 0
         --datasets.vla_data.stage_history.offsets '[]' ) ;;
  confidence_filter_02)
    OV=( --framework.stage_world_model.loss_weight 0.1
         --framework.stage_world_model.stage_tracker_loss_weight 0.05
         --framework.stage_flow_optimization.enabled false
         --datasets.vla_data.stage_annotations.confidence_threshold 0.2 ) ;;
  confidence_filter_05)
    OV=( --framework.stage_world_model.loss_weight 0.1
         --framework.stage_world_model.stage_tracker_loss_weight 0.05
         --framework.stage_flow_optimization.enabled false
         --datasets.vla_data.stage_annotations.confidence_threshold 0.5 ) ;;
  spf_beta_05|spf_beta_20|spf_prox_001|spf_prox_010)
    case "$EXP" in
      spf_beta_05) extra=( --framework.stage_flow_optimization.beta 0.5 ) ;;
      spf_beta_20) extra=( --framework.stage_flow_optimization.beta 2.0 ) ;;
      spf_prox_001) extra=( --framework.stage_flow_optimization.proximal_weight 0.01 ) ;;
      spf_prox_010) extra=( --framework.stage_flow_optimization.proximal_weight 0.10 ) ;;
    esac
    OV=( --framework.stage_world_model.loss_weight 0.1
         --framework.stage_world_model.stage_tracker_loss_weight 0.05
         --framework.stage_world_model.dynamics_loss_weight 0.1
         --framework.stage_flow_optimization.enabled true
         --framework.stage_flow_optimization.reward_weighting true
         --framework.stage_flow_optimization.proximal_weight 0.05
         --trainer.pretrained_checkpoint "$BC_CHECKPOINT"
         --trainer.reload_modules action_model
         --datasets.vla_data.fixed_horizon_target.include_target_image true
         "${extra[@]}" ) ;;
  *)
    echo "[ERROR] unknown experiment: $EXP"; echo "Run with --list to see options."; exit 1 ;;
esac

# Every stage-aware comparison starts from the exact formal BC action head.
# This is also the frozen v_ref source for SPF, matching the paper's training
# protocol. The baseline itself is the only from-scratch action-head run.
if [[ "$EXP" != "qwen_gr00t_bc_baseline" ]]; then
  if [[ ! -s "$BC_CHECKPOINT" ]]; then
    echo "[ERROR] formal BC checkpoint is missing: $BC_CHECKPOINT" >&2
    echo "Train qwen_gr00t_bc_baseline first or set BC_CHECKPOINT explicitly." >&2
    exit 1
  fi
  OV+=( --trainer.pretrained_checkpoint "$BC_CHECKPOINT"
        --trainer.reload_modules action_model )
fi

echo "============================================================"
echo " Experiment : $EXP"
echo " Config     : $CONFIG"
echo " Out        : $RUN_ROOT_DIR/$RUN_ID"
echo " Steps      : $MAX_TRAIN_STEPS (ckpt every $SAVE_INTERVAL)"
echo " Seed       : $SEED"
echo "============================================================"
set -x
"$ACCELERATE_BIN" launch \
  --num_processes 1 --num_machines 1 --mixed_precision no --dynamo_backend no \
  -m starVLA.training.train_starvla \
  --config_yaml "$CONFIG" \
  "${COMMON[@]}" "${OV[@]}"
