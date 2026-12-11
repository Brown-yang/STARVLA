"""Summarize cost and overhead artifacts for Stage-Normalized VLA.

The paper idea requires reporting annotation cost, training cost, inference
overhead, and added parameters. This script writes rows matching
``results_schema/efficiency_costs.csv`` and accepts either explicit CLI values
or lightweight JSONL/CSV logs.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


EFFICIENCY_COLUMNS = [
    "experiment",
    "stage_annotation_cost_hours",
    "stage_annotation_model",
    "train_gpu_hours",
    "inference_extra_ms",
    "params_added",
    "artifact_path",
]


def _parse_number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _read_rows(path: str | Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    path = Path(path)
    if not path.exists():
        return []
    if path.suffix.lower() == ".jsonl":
        rows = []
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    if path.suffix.lower() == ".json":
        with open(path, "r") as f:
            payload = json.load(f)
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict):
            for key in ("rows", "events", "records"):
                if isinstance(payload.get(key), list):
                    return payload[key]
            return [payload]
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def _first_numeric(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> float | None:
    for row in rows:
        for key in keys:
            if key in row:
                number = _parse_number(row[key])
                if number is not None:
                    return number
    return None


def _sum_numeric(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> float | None:
    total = 0.0
    seen = False
    for row in rows:
        for key in keys:
            if key in row:
                number = _parse_number(row[key])
                if number is not None:
                    total += number
                    seen = True
                    break
    return total if seen else None


def _mean_numeric(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> float | None:
    values = []
    for row in rows:
        for key in keys:
            if key in row:
                number = _parse_number(row[key])
                if number is not None:
                    values.append(number)
                    break
    return sum(values) / len(values) if values else None


def _annotation_hours(rows: list[dict[str, Any]]) -> float | None:
    direct = _sum_numeric(rows, ("annotation_hours", "stage_annotation_cost_hours", "cost_hours", "hours"))
    if direct is not None:
        return direct
    seconds = _sum_numeric(rows, ("annotation_seconds", "duration_seconds", "elapsed_seconds", "seconds"))
    if seconds is not None:
        return seconds / 3600.0
    return None


def _train_gpu_hours(rows: list[dict[str, Any]], default_num_gpus: float = 1.0) -> float | None:
    direct = _first_numeric(rows, ("train_gpu_hours", "gpu_hours"))
    if direct is not None:
        return direct

    seconds = _first_numeric(rows, ("train_seconds", "elapsed_seconds", "duration_seconds", "wall_seconds"))
    if seconds is None:
        return None
    num_gpus = _first_numeric(rows, ("num_gpus", "world_size", "gpu_count"))
    if num_gpus is None:
        num_gpus = default_num_gpus
    return seconds * num_gpus / 3600.0


def _inference_extra_ms(
    rows: list[dict[str, Any]], baseline_rows: list[dict[str, Any]] | None = None
) -> float | None:
    direct = _first_numeric(rows, ("inference_extra_ms", "extra_ms", "overhead_ms"))
    if direct is not None:
        return direct
    method = _first_numeric(
        rows,
        ("method_latency_ms", "stage_latency_ms", "latency_ms", "inference_latency_ms_mean"),
    )
    baseline = _first_numeric(rows, ("baseline_latency_ms", "base_latency_ms"))
    if method is not None and baseline is not None:
        return method - baseline
    if baseline_rows:
        method = _mean_numeric(
            rows,
            ("method_latency_ms", "stage_latency_ms", "latency_ms", "inference_latency_ms_mean"),
        )
        baseline = _mean_numeric(
            baseline_rows,
            ("baseline_latency_ms", "base_latency_ms", "latency_ms", "inference_latency_ms_mean"),
        )
        if method is not None and baseline is not None:
            return method - baseline
    return None


def _format_number(value: Any, decimals: int = 6) -> str:
    number = _parse_number(value)
    if number is None:
        return "" if value is None else str(value)
    return f"{number:.{decimals}f}"


def count_stage_model_parameters(config_path: str | Path) -> int:
    """Instantiate only the lightweight added module and count its parameters."""
    from starVLA.model.modules.world_model.stage_normalized import StageNormalizedWorldModel

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    framework = config["framework"]
    action_cfg = framework["action_model"]
    stage_cfg = framework["stage_world_model"]
    latent_dim = int(framework["qwenvl"]["vl_hidden_dim"])
    model = StageNormalizedWorldModel(
        latent_dim=latent_dim,
        action_dim=int(action_cfg["action_dim"]),
        action_horizon=int(action_cfg["action_horizon"]),
        num_stages=int(stage_cfg.get("num_stages", 16)),
        hidden_dim=int(stage_cfg.get("hidden_dim", latent_dim)),
        num_stage_tokens=int(stage_cfg.get("num_stage_tokens", 1)),
        action_conditioning=bool(stage_cfg.get("action_conditioning", True)),
        reward_alpha=float(stage_cfg.get("reward_alpha", 0.1)),
        use_stage_tracker=bool(stage_cfg.get("use_stage_tracker", True)),
        stage_teacher_forcing_ratio=float(stage_cfg.get("stage_teacher_forcing_ratio", 1.0)),
        condition_mode=str(stage_cfg.get("condition_mode", "stage_goal")),
        use_stage_condition=bool(stage_cfg.get("use_stage_condition", True)),
    )
    return sum(parameter.numel() for parameter in model.parameters())


def summarize_efficiency_costs(
    *,
    experiment: str,
    annotation_log: str | Path | None = None,
    train_log: str | Path | None = None,
    inference_log: str | Path | None = None,
    baseline_inference_log: str | Path | None = None,
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    defaults = dict(defaults or {})
    annotation_rows = _read_rows(annotation_log)
    train_rows = _read_rows(train_log)
    inference_rows = _read_rows(inference_log)
    baseline_inference_rows = _read_rows(baseline_inference_log)

    annotation_hours = defaults.get("stage_annotation_cost_hours")
    if annotation_hours in (None, ""):
        annotation_hours = _annotation_hours(annotation_rows)

    train_gpu_hours = defaults.get("train_gpu_hours")
    if train_gpu_hours in (None, ""):
        train_gpu_hours = _train_gpu_hours(train_rows, default_num_gpus=float(defaults.get("num_gpus", 1.0) or 1.0))

    inference_extra_ms = defaults.get("inference_extra_ms")
    if inference_extra_ms in (None, ""):
        inference_extra_ms = _inference_extra_ms(inference_rows, baseline_inference_rows)

    stage_annotation_model = defaults.get("stage_annotation_model")
    if not stage_annotation_model:
        stage_annotation_model = ""
        for row in annotation_rows:
            stage_annotation_model = row.get("stage_annotation_model") or row.get("model") or row.get("annotator") or ""
            if stage_annotation_model:
                break

    artifact_paths = [
        str(path) for path in (annotation_log, train_log, inference_log, baseline_inference_log) if path
    ]
    return {
        "experiment": experiment,
        "stage_annotation_cost_hours": _format_number(annotation_hours),
        "stage_annotation_model": stage_annotation_model,
        "train_gpu_hours": _format_number(train_gpu_hours),
        "inference_extra_ms": _format_number(inference_extra_ms),
        "params_added": defaults.get("params_added", ""),
        "artifact_path": ";".join(artifact_paths),
    }


def write_rows(rows: list[dict[str, Any]], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EFFICIENCY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in EFFICIENCY_COLUMNS})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="paper/results/efficiency_costs.csv")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--annotation-log", default=None)
    parser.add_argument("--train-log", default=None)
    parser.add_argument("--inference-log", default=None)
    parser.add_argument("--baseline-inference-log", default=None)
    parser.add_argument("--stage-annotation-cost-hours", default="")
    parser.add_argument("--stage-annotation-model", default="")
    parser.add_argument("--train-gpu-hours", default="")
    parser.add_argument("--num-gpus", default="1")
    parser.add_argument("--inference-extra-ms", default="")
    parser.add_argument("--params-added", default="")
    parser.add_argument("--model-config", default=None, help="Compute params_added from this training YAML.")
    args = parser.parse_args(argv)

    params_added = args.params_added
    if params_added == "" and args.model_config:
        params_added = count_stage_model_parameters(args.model_config)

    row = summarize_efficiency_costs(
        experiment=args.experiment,
        annotation_log=args.annotation_log,
        train_log=args.train_log,
        inference_log=args.inference_log,
        baseline_inference_log=args.baseline_inference_log,
        defaults={
            "stage_annotation_cost_hours": args.stage_annotation_cost_hours,
            "stage_annotation_model": args.stage_annotation_model,
            "train_gpu_hours": args.train_gpu_hours,
            "num_gpus": args.num_gpus,
            "inference_extra_ms": args.inference_extra_ms,
            "params_added": params_added,
        },
    )
    write_rows([row], args.output)
    print(f"Wrote efficiency-cost summary to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
