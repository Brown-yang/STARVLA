"""Normalize benchmark evaluator outputs into StageNormalizedVLA result CSVs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


COLUMNS = {
    "libero": [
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
    "calvin": [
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
    "rlbench": [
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
    "ablation": [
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
    "stagewise": [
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
}


def _read_rows(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        rows = []
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return _expand_payload(rows)
    if path.suffix.lower() == ".json":
        with open(path, "r") as f:
            return _expand_payload(json.load(f))
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def _expand_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        rows = []
        for item in payload:
            rows.extend(_expand_payload(item))
        return rows
    if not isinstance(payload, dict):
        return []
    for key in ("rows", "results", "episodes", "tasks", "chains", "stagewise"):
        if isinstance(payload.get(key), list):
            parent = {k: v for k, v in payload.items() if k != key}
            rows = []
            for item in payload[key]:
                if isinstance(item, dict):
                    rows.append({**parent, **item})
            return rows
    return [payload]


def _first(row: dict[str, Any], keys: tuple[str, ...], default: Any = "") -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return default


def _number(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _format(value: Any) -> str:
    number = _number(value)
    if number is None:
        return "" if value is None else str(value)
    return f"{number:.6f}"


def _success_rate(row: dict[str, Any]) -> tuple[float | None, int | None]:
    rate = _number(_first(row, ("success_rate", "sr", "rate", "value"), None))
    episodes = _number(_first(row, ("eval_episodes", "episodes", "num_episodes", "trials", "n"), None))
    successes = _number(_first(row, ("successes", "num_successes", "success_count"), None))
    if rate is None and successes is not None and episodes:
        rate = successes / episodes
    return rate, int(episodes) if episodes is not None else None


def _binomial_ci(rate: float | None, episodes: int | None) -> tuple[str, str]:
    if rate is None or not episodes:
        return "", ""
    # Wilson score interval is well behaved for small n and rates near 0/1,
    # unlike the symmetric Wald/normal approximation.
    z = 1.96
    denominator = 1.0 + z * z / episodes
    center = (rate + z * z / (2.0 * episodes)) / denominator
    radius = (
        z
        * math.sqrt(max(0.0, rate * (1.0 - rate) / episodes + z * z / (4.0 * episodes * episodes)))
        / denominator
    )
    return _format(max(0.0, center - radius)), _format(min(1.0, center + radius))


def _common(row: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    return {
        "experiment": defaults.get("experiment") or _first(row, ("experiment", "method", "name"), ""),
        "seed": defaults.get("seed") or _first(row, ("seed",), ""),
        "checkpoint": defaults.get("checkpoint") or _first(row, ("checkpoint", "ckpt"), ""),
        "config": defaults.get("config") or _first(row, ("config", "config_path"), ""),
    }


def summarize_eval_results(
    *,
    kind: str,
    input_path: str | Path,
    defaults: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    defaults = dict(defaults or {})
    rows = _read_rows(input_path)
    out = []
    for row in rows:
        common = _common(row, defaults)
        rate, episodes = _success_rate(row)
        ci_low = defaults.get("ci_low") or _first(row, ("ci_low", "confidence_interval_low"), "")
        ci_high = defaults.get("ci_high") or _first(row, ("ci_high", "confidence_interval_high"), "")
        if (ci_low == "" or ci_high == "") and rate is not None:
            ci_low, ci_high = _binomial_ci(rate, episodes)

        if kind == "libero":
            out.append(
                {
                    **common,
                    "task_suite": defaults.get("split") or _first(
                        row, ("task_suite", "suite"), ""
                    ),
                    "scope": _first(row, ("event", "scope"), ""),
                    "task": _first(row, ("task", "task_name"), ""),
                    "eval_episodes": episodes or "",
                    "success_rate": _format(rate),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "artifact_path": str(input_path),
                }
            )
        elif kind == "calvin":
            out.append(
                {
                    **common,
                    "split": defaults.get("split") or _first(row, ("split",), ""),
                    "chain_length": _first(row, ("chain_length", "chain", "length"), ""),
                    "eval_episodes": episodes or "",
                    "success_rate": _format(rate),
                    "completed_subtasks_mean": _format(
                        _first(row, ("completed_subtasks_mean", "avg_completed_subtasks", "completed_mean"), "")
                    ),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "artifact_path": str(input_path),
                }
            )
        elif kind == "rlbench":
            out.append(
                {
                    **common,
                    "task": _first(row, ("task", "task_name"), defaults.get("task", "")),
                    "eval_episodes": episodes or "",
                    "success_rate": _format(rate),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "artifact_path": str(input_path),
                }
            )
        elif kind == "ablation":
            metric = _first(row, ("metric",), defaults.get("metric", "success_rate"))
            value = _first(row, ("value", metric), rate if rate is not None else "")
            out.append(
                {
                    **common,
                    "benchmark": defaults.get("benchmark") or _first(row, ("benchmark",), ""),
                    "metric": metric,
                    "value": _format(value),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "artifact_path": str(input_path),
                }
            )
        elif kind == "stagewise":
            stage_rate = _number(_first(row, ("stage_success_rate", "success_rate", "sr"), None))
            stage_ci_low = defaults.get("ci_low") or _first(row, ("ci_low", "confidence_interval_low"), "")
            stage_ci_high = defaults.get("ci_high") or _first(
                row, ("ci_high", "confidence_interval_high"), ""
            )
            if (stage_ci_low == "" or stage_ci_high == "") and stage_rate is not None:
                stage_ci_low, stage_ci_high = _binomial_ci(stage_rate, episodes)
            out.append(
                {
                    **common,
                    "benchmark": defaults.get("benchmark") or _first(row, ("benchmark",), ""),
                    "task": _first(row, ("task", "task_name"), defaults.get("task", "")),
                    "stage_name": _first(row, ("stage_name", "stage"), ""),
                    "stage_id": _first(row, ("stage_id",), ""),
                    "stage_success_rate": _format(stage_rate),
                    "stage_completion_error": _format(
                        _first(row, ("stage_completion_error", "completion_error", "error"), "")
                    ),
                    "eval_episodes": episodes or "",
                    "ci_low": stage_ci_low,
                    "ci_high": stage_ci_high,
                    "artifact_path": str(input_path),
                }
            )
        else:
            raise ValueError(f"Unknown result kind: {kind}")
    return out


def write_rows(rows: list[dict[str, Any]], output_path: str | Path, kind: str) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = COLUMNS[kind]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True, choices=sorted(COLUMNS))
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--experiment", default="")
    parser.add_argument("--seed", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--config", default="")
    parser.add_argument("--benchmark", default="")
    parser.add_argument("--split", default="")
    parser.add_argument("--task", default="")
    parser.add_argument("--metric", default="")
    parser.add_argument("--ci-low", default="")
    parser.add_argument("--ci-high", default="")
    args = parser.parse_args(argv)

    rows = summarize_eval_results(
        kind=args.kind,
        input_path=args.input,
        defaults={
            "experiment": args.experiment,
            "seed": args.seed,
            "checkpoint": args.checkpoint,
            "config": args.config,
            "benchmark": args.benchmark,
            "split": args.split,
            "task": args.task,
            "metric": args.metric,
            "ci_low": args.ci_low,
            "ci_high": args.ci_high,
        },
    )
    write_rows(rows, args.output, args.kind)
    print(f"Wrote {len(rows)} {args.kind} result rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
