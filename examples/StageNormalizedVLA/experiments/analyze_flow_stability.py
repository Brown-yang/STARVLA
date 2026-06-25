"""Summarize flow-optimization stability from train logs.

Inputs can be JSONL or CSV.  The script looks for loss-like fields, gradient
norm fields, and optional SPF hyperparameters, then writes a row matching
``results_schema/flow_stability.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


FLOW_STABILITY_COLUMNS = [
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
]


def _parse_number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out


def _read_rows(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        rows = []
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def summarize_flow_stability(log_path: str | Path, defaults: dict[str, Any] = None) -> dict[str, Any]:
    rows = _read_rows(log_path)
    defaults = dict(defaults or {})

    loss_nan_count = 0
    grad_norm_max = 0.0
    success_rate = defaults.get("success_rate", "")
    for row in rows:
        row_has_nonfinite_loss = False
        for key, value in row.items():
            number = _parse_number(value)
            if number is None:
                continue
            key_lower = key.lower()
            if "loss" in key_lower and not math.isfinite(number):
                row_has_nonfinite_loss = True
            if "grad_norm" in key_lower or "gradient_norm" in key_lower:
                if math.isfinite(number):
                    grad_norm_max = max(grad_norm_max, number)
            if key_lower in {"success_rate", "sr"} and math.isfinite(number):
                success_rate = number
        if row_has_nonfinite_loss:
            loss_nan_count += 1

    first = rows[0] if rows else {}
    out = {
        "experiment": defaults.get("experiment", first.get("experiment", "")),
        "seed": defaults.get("seed", first.get("seed", "")),
        "checkpoint": defaults.get("checkpoint", first.get("checkpoint", "")),
        "config": defaults.get("config", first.get("config", "")),
        "beta": defaults.get("beta", first.get("beta", "")),
        "weight_min": defaults.get("weight_min", first.get("weight_min", "")),
        "weight_max": defaults.get("weight_max", first.get("weight_max", "")),
        "proximal_weight": defaults.get("proximal_weight", first.get("proximal_weight", "")),
        "loss_nan_count": loss_nan_count,
        "grad_norm_max": f"{grad_norm_max:.6f}",
        "success_rate": success_rate,
        "artifact_path": str(log_path),
    }
    return out


def write_rows(rows: list[dict[str, Any]], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FLOW_STABILITY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in FLOW_STABILITY_COLUMNS})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--output", default="paper/results/flow_stability.csv")
    parser.add_argument("--experiment", default="")
    parser.add_argument("--seed", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--config", default="")
    parser.add_argument("--beta", default="")
    parser.add_argument("--weight-min", default="")
    parser.add_argument("--weight-max", default="")
    parser.add_argument("--proximal-weight", default="")
    parser.add_argument("--success-rate", default="")
    args = parser.parse_args(argv)

    row = summarize_flow_stability(
        args.log,
        defaults={
            "experiment": args.experiment,
            "seed": args.seed,
            "checkpoint": args.checkpoint,
            "config": args.config,
            "beta": args.beta,
            "weight_min": args.weight_min,
            "weight_max": args.weight_max,
            "proximal_weight": args.proximal_weight,
            "success_rate": args.success_rate,
        },
    )
    write_rows([row], args.output)
    print(f"Wrote flow-stability summary to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
