"""Audit the StageNormalizedVLA reproduction scaffold.

This checker validates files, config keys, ablation coverage, and result
artifact entry points. It intentionally avoids importing the full VLA stack so
it can run in lightweight environments.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import yaml


REQUIRED_FILES = [
    "current_idea_stage_normalized_vla.md",
    "examples/StageNormalizedVLA/paper_reported_results.json",
    "starVLA/model/modules/world_model/stage_normalized.py",
    "starVLA/model/framework/VLM4A/QwenStageGR00T.py",
    "starVLA/model/modules/action_model/flow_losses.py",
    "starVLA/dataloader/stage_annotations.py",
    "starVLA/dataloader/video_llm_stage_annotator.py",
    "starVLA/training/trainer_utils/latent_artifacts.py",
    "starVLA/training/trainer_utils/metrics.py",
    "examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_libero.yaml",
    "examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_libero_qwen25_published_bc.yaml",
    "examples/StageNormalizedVLA/train_files/starvla_stage_gr00t_calvin.yaml",
    "examples/StageNormalizedVLA/experiments/ablation_manifest.yaml",
    "examples/StageNormalizedVLA/experiments/render_ablation_commands.py",
    "examples/StageNormalizedVLA/experiments/check_runtime_assets.py",
    "examples/StageNormalizedVLA/experiments/verify_download_assets.py",
    "examples/StageNormalizedVLA/experiments/verify_seed_reproducibility.py",
    "examples/StageNormalizedVLA/experiments/verify_stage_flow_warmup.py",
    "examples/StageNormalizedVLA/experiments/verify_training_dataset_coverage.py",
    "examples/StageNormalizedVLA/experiments/smoke_stage_dataloader.py",
    "examples/StageNormalizedVLA/experiments/smoke_stage_model.py",
    "examples/StageNormalizedVLA/experiments/analyze_eval_results.py",
    "examples/StageNormalizedVLA/experiments/analyze_latent_quality.py",
    "examples/StageNormalizedVLA/experiments/analyze_annotation_quality.py",
    "examples/StageNormalizedVLA/experiments/analyze_stage_tracker_rollout.py",
    "examples/StageNormalizedVLA/experiments/analyze_flow_stability.py",
    "examples/StageNormalizedVLA/experiments/build_flow_stability_curve.py",
    "examples/StageNormalizedVLA/experiments/extract_qualitative_stage_frames.py",
    "examples/StageNormalizedVLA/experiments/plot_reproduction_figures.py",
    "examples/StageNormalizedVLA/experiments/report_reproduction_status.py",
    "examples/StageNormalizedVLA/experiments/analyze_stage_goal_similarity.py",
    "examples/StageNormalizedVLA/experiments/analyze_efficiency_costs.py",
    "examples/StageNormalizedVLA/experiments/aggregate_libero_bootstrap.py",
    "examples/StageNormalizedVLA/experiments/build_final_paper_tables.py",
    "examples/StageNormalizedVLA/experiments/aggregate_real_robot.py",
    "examples/StageNormalizedVLA/scripts/setup_libero_env.sh",
    "examples/StageNormalizedVLA/scripts/download_official_libero_goal.sh",
    "examples/StageNormalizedVLA/scripts/run_libero_eval.sh",
    "examples/StageNormalizedVLA/scripts/run_paper_training_queue.sh",
    "examples/StageNormalizedVLA/scripts/watch_paper_training_queue.sh",
    "examples/StageNormalizedVLA/scripts/watch_official_libero_goal_download.sh",
    "examples/StageNormalizedVLA/scripts/smoke_first_stage_checkpoint.sh",
    "examples/StageNormalizedVLA/scripts/evaluate_flow_stability_curve.sh",
    "examples/StageNormalizedVLA/scripts/evaluate_qualitative_rollouts.sh",
    "examples/StageNormalizedVLA/scripts/run_paper_diagnostics.sh",
    "examples/StageNormalizedVLA/scripts/watch_paper_diagnostics.sh",
    "examples/StageNormalizedVLA/scripts/watch_reproduction_status.sh",
    "examples/StageNormalizedVLA/REAL_ROBOT_REPRODUCTION.md",
    "examples/StageNormalizedVLA/DOWNLOAD_MANIFEST.md",
]

REQUIRED_SCHEMAS = {
    "libero_task_results.csv": [
        "experiment",
        "seed",
        "checkpoint",
        "config",
        "task_suite",
        "scope",
        "task",
        "eval_episodes",
        "success_rate",
        "ci_low",
        "ci_high",
        "artifact_path",
    ],
    "calvin_chain_results.csv": [
        "experiment",
        "seed",
        "checkpoint",
        "config",
        "split",
        "chain_length",
        "eval_episodes",
        "success_rate",
        "completed_subtasks_mean",
        "ci_low",
        "ci_high",
        "artifact_path",
    ],
    "rlbench_task_results.csv": [
        "experiment",
        "seed",
        "checkpoint",
        "config",
        "task",
        "eval_episodes",
        "success_rate",
        "ci_low",
        "ci_high",
        "artifact_path",
    ],
    "ablation_results.csv": [
        "experiment",
        "seed",
        "checkpoint",
        "config",
        "benchmark",
        "metric",
        "value",
        "ci_low",
        "ci_high",
        "artifact_path",
    ],
    "stagewise_results.csv": [
        "experiment",
        "seed",
        "checkpoint",
        "config",
        "benchmark",
        "task",
        "stage_name",
        "stage_id",
        "stage_success_rate",
        "stage_completion_error",
        "eval_episodes",
        "ci_low",
        "ci_high",
        "artifact_path",
    ],
    "latent_quality.csv": [
        "experiment",
        "seed",
        "checkpoint",
        "config",
        "target_type",
        "stage_name",
        "silhouette_score",
        "intra_stage_distance",
        "inter_stage_distance",
        "artifact_path",
    ],
    "annotation_quality.csv": [
        "annotation_source",
        "dataset",
        "trajectories",
        "segments",
        "covered_steps",
        "filtered_segments",
        "confidence_threshold",
        "agreement_with_oracle",
        "artifact_path",
    ],
    "flow_stability.csv": [
        "experiment",
        "seed",
        "checkpoint",
        "config",
        "beta",
        "weight_min",
        "weight_max",
        "proximal_weight",
        "loss_nan_count",
        "grad_norm_max",
        "success_rate",
        "artifact_path",
    ],
    "efficiency_costs.csv": [
        "experiment",
        "stage_annotation_cost_hours",
        "stage_annotation_model",
        "train_gpu_hours",
        "inference_extra_ms",
        "params_added",
        "artifact_path",
    ],
}

REQUIRED_EXPERIMENTS = {
    "qwen_gr00t_bc_baseline",
    "stage_condition_only",
    "fixed_horizon_wm",
    "stage_normalized_wm",
    "uniform_stage_source",
    "coarse_phase_source",
    "oracle_stage_source",
    "stage_normalized_wm_full_spf",
    "stage_flow_without_proximal",
    "predicted_stage_tracker_rollout",
}


def _read_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def _get_nested(data: dict[str, Any], dotted: str) -> Any:
    value: Any = data
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _check_files(root: Path) -> list[str]:
    errors = []
    for rel_path in REQUIRED_FILES:
        if not (root / rel_path).exists():
            errors.append(f"missing required file: {rel_path}")
    return errors


def _check_config(root: Path) -> list[str]:
    errors = []
    config_path = (
        root
        / "examples/StageNormalizedVLA/train_files/"
        "starvla_stage_gr00t_libero_qwen25_published_bc.yaml"
    )
    if not config_path.exists():
        return ["missing training config"]
    config = _read_yaml(config_path)
    expected_values = {
        "framework.name": "QwenStageGR00T",
        "framework.qwenvl.base_vlm": "./playground/Pretrained_models/Qwen2.5-VL-3B-Instruct",
        "framework.action_model.action_horizon": 8,
        "framework.stage_world_model.target_mode": "stage_completion",
        "framework.stage_world_model.condition_mode": "stage_goal",
        "framework.stage_world_model.use_stage_condition": True,
        "framework.stage_world_model.stage_id_key": "stage_id",
        "framework.stage_world_model.tracker_history_length": 2,
        "framework.stage_world_model.stage_teacher_forcing_ratio": 0.9,
        "framework.stage_flow_optimization.reward_weighting": True,
        "framework.stage_flow_optimization.require_pretrained_reference": True,
        "framework.stage_flow_optimization.reward_warmup_steps": 1000,
        "datasets.vla_data.stage_annotations.include_stage_end_image": True,
        "datasets.vla_data.fixed_horizon_target.horizon": 8,
        "datasets.vla_data.data_root_dir": "playground/Datasets/LEROBOT_LIBERO_DATA",
        "datasets.vla_data.data_mix": "libero_goal",
        "trainer.pretrained_checkpoint": (
            "playground/Pretrained_models/Qwen2.5-VL-GR00T-LIBERO-4in1/"
            "checkpoints/steps_30000_pytorch_model.pt"
        ),
        "trainer.reload_modules": "action_model",
        "trainer.max_train_steps": 100000,
        "trainer.save_interval": 5000,
        "trainer.freeze_modules": "qwen_vl_interface",
    }
    for dotted, expected in expected_values.items():
        actual = _get_nested(config, dotted)
        if actual != expected:
            errors.append(f"config {dotted} expected {expected!r}, got {actual!r}")

    required_stage_keys = {
        "loss_weight",
        "stage_tracker_loss_weight",
        "dynamics_loss_weight",
        "goal_latent_keys",
        "stage_end_image_key",
        "fixed_horizon_latent_key",
        "fixed_horizon_image_key",
        "latent_artifact_path",
    }
    stage_cfg = _get_nested(config, "framework.stage_world_model") or {}
    missing = required_stage_keys.difference(stage_cfg.keys())
    if missing:
        errors.append(f"stage_world_model missing keys: {sorted(missing)}")
    return errors


def _check_manifest(root: Path) -> list[str]:
    errors = []
    manifest_path = root / "examples/StageNormalizedVLA/experiments/ablation_manifest.yaml"
    if not manifest_path.exists():
        return ["missing ablation manifest"]
    manifest = _read_yaml(manifest_path)
    experiments = manifest.get("experiments", [])
    names = {experiment.get("name") for experiment in experiments}
    missing = REQUIRED_EXPERIMENTS.difference(names)
    if missing:
        errors.append(f"ablation manifest missing experiments: {sorted(missing)}")

    by_name = {experiment.get("name"): experiment for experiment in experiments}
    baseline_overrides = (by_name.get("qwen_gr00t_bc_baseline", {}).get("overrides", {}) or {})
    if baseline_overrides.get("trainer.pretrained_checkpoint") is not None:
        errors.append("formal BC must not initialize from a LIBERO-trained checkpoint")
    if baseline_overrides.get("framework.name") != "QwenGR00T":
        errors.append("formal BC must use the QwenGR00T framework")

    formal_bc_initialized = {
        "stage_condition_only",
        "fixed_horizon_wm",
        "stage_normalized_wm",
        "uniform_stage_source",
        "coarse_phase_source",
        "stage_flow_without_proximal",
        "stage_normalized_wm_full_spf",
    }
    for name in formal_bc_initialized:
        overrides = (by_name.get(name, {}).get("overrides", {}) or {})
        if overrides.get("trainer.pretrained_checkpoint") != "${BC_CHECKPOINT}":
            errors.append(f"{name} must initialize from the formal BC checkpoint")
        if overrides.get("trainer.reload_modules") != "action_model":
            errors.append(f"{name} must reload the formal BC action_model")

    non_spf_world_models = {
        "stage_condition_only",
        "fixed_horizon_wm",
        "stage_normalized_wm",
        "uniform_stage_source",
        "coarse_phase_source",
    }
    for name in non_spf_world_models:
        overrides = (by_name.get(name, {}).get("overrides", {}) or {})
        if overrides.get("framework.stage_world_model.dynamics_loss_weight") != 0.0:
            errors.append(f"{name} must not train the SPF-only dynamics predictor")

    full = by_name.get("stage_normalized_wm_full_spf", {})
    full_overrides = full.get("overrides", {}) or {}
    if full_overrides.get("framework.stage_flow_optimization.enabled") is not True:
        errors.append("full SPF experiment must enable framework.stage_flow_optimization.enabled")
    if "stage_proximal_loss" not in (full.get("expected_metrics", []) or []):
        errors.append("full SPF experiment must expect stage_proximal_loss")
    if "stage_weighted_flow_loss" not in (full.get("expected_metrics", []) or []):
        errors.append("full SPF experiment must distinguish weighted and raw flow losses")
    if not full_overrides.get("trainer.pretrained_checkpoint"):
        errors.append("full SPF experiment must load a trained BC checkpoint")
    if full_overrides.get("trainer.reload_modules") != "action_model":
        errors.append("full SPF experiment must initialize from the BC action_model")
    if full_overrides.get("datasets.vla_data.fixed_horizon_target.include_target_image") is not True:
        errors.append("full SPF experiment must provide fixed-horizon dynamics targets")
    if float(full_overrides.get("framework.stage_world_model.dynamics_loss_weight", 0.0)) <= 0:
        errors.append("full SPF experiment must train the action-conditioned dynamics model")

    fixed = by_name.get("fixed_horizon_wm", {})
    fixed_overrides = fixed.get("overrides", {}) or {}
    if fixed_overrides.get("framework.stage_world_model.target_mode") != "fixed_horizon":
        errors.append("fixed_horizon_wm must set target_mode=fixed_horizon")
    if fixed_overrides.get("framework.stage_world_model.use_stage_condition") is not False:
        errors.append("fixed_horizon_wm must not use semantic stage conditioning")

    condition_only = by_name.get("stage_condition_only", {})
    condition_overrides = condition_only.get("overrides", {}) or {}
    if condition_overrides.get("framework.stage_world_model.loss_weight") != 0.0:
        errors.append("stage_condition_only must set loss_weight=0.0")
    if condition_overrides.get("framework.stage_world_model.dynamics_loss_weight") != 0.0:
        errors.append("stage_condition_only must set dynamics_loss_weight=0.0")
    if float(condition_overrides.get("framework.stage_world_model.stage_tracker_loss_weight", 0.0)) <= 0:
        errors.append("stage_condition_only must train the online stage tracker")
    if condition_overrides.get("framework.stage_world_model.condition_mode") != "stage_label":
        errors.append("stage_condition_only must use stage_label conditioning")
    return errors


def _check_schemas(root: Path) -> list[str]:
    errors = []
    schema_dir = root / "examples/StageNormalizedVLA/results_schema"
    for name, expected in REQUIRED_SCHEMAS.items():
        path = schema_dir / name
        if not path.exists():
            errors.append(f"missing result schema: {name}")
            continue
        with open(path, "r", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, [])
        if header != expected:
            errors.append(f"schema {name} header mismatch: expected {expected}, got {header}")
    return errors


def run_audit(root: str | Path = ".") -> dict[str, Any]:
    root = Path(root)
    checks = {
        "files": _check_files(root),
        "config": _check_config(root),
        "manifest": _check_manifest(root),
        "schemas": _check_schemas(root),
    }
    errors = [error for group in checks.values() for error in group]
    return {
        "ok": not errors,
        "errors": errors,
        "checks": {name: "ok" if not group_errors else "failed" for name, group_errors in checks.items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    args = parser.parse_args(argv)

    result = run_audit(args.root)
    for name, status in result["checks"].items():
        print(f"{name}: {status}")
    if result["errors"]:
        for error in result["errors"]:
            print(f"ERROR: {error}")
        return 1
    print("StageNormalizedVLA reproduction scaffold audit passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
