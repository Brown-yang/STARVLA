"""Build strict final-paper Table 2/3 CSVs from method bootstrap artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


TABLES = {
    "table2_libero_goal.csv": [
        ("GR00T BC", "qwen_gr00t_bc_baseline"),
        ("Stage label only", "stage_condition_only"),
        ("Fixed-H WM (t+8)", "fixed_horizon_wm"),
        ("Stage-Normalized WM", "stage_normalized_wm"),
        ("Full SG-Prox", "stage_normalized_wm_full_spf"),
    ],
    "table3_ablations.csv": [
        ("BC", "qwen_gr00t_bc_baseline"),
        ("Stage label only", "stage_condition_only"),
        ("Fixed-H WM", "fixed_horizon_wm"),
        ("Uniform stages", "uniform_stage_source"),
        ("Coarse phases", "coarse_phase_source"),
        ("Video-LLM WM", "stage_normalized_wm"),
        ("No proximal", "stage_flow_without_proximal"),
        ("Full method", "stage_normalized_wm_full_spf"),
    ],
}

REFERENCE_PATH = Path(__file__).resolve().parents[1] / "paper_reported_results.json"


def _load_method(results_dir: Path, method: str) -> dict:
    path = results_dir / f"{method}_bootstrap.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing final method aggregate: {path}")
    payload = json.loads(path.read_text())
    if payload.get("method") != method:
        raise ValueError(f"Method mismatch in {path}: {payload.get('method')!r} != {method!r}")
    result = payload.get("all_tasks", {})
    if len(result.get("seeds", [])) != 3:
        raise ValueError(f"{method}: expected 3 seeds, got {result.get('seeds')}")
    if len(result.get("tasks", [])) != 10:
        raise ValueError(f"{method}: expected 10 tasks, got {result.get('tasks')}")
    if int(result.get("eval_episodes", -1)) != 1500:
        raise ValueError(f"{method}: expected 1500 episodes, got {result.get('eval_episodes')}")
    counts = result.get("episodes_per_seed_task", {})
    if len(counts) != 30 or any(int(value) != 50 for value in counts.values()):
        raise ValueError(f"{method}: invalid per-seed/task episode grid")
    return result


def build(results_dir: Path, output_dir: Path) -> list[Path]:
    methods = {method for rows in TABLES.values() for _, method in rows}
    loaded = {method: _load_method(results_dir, method) for method in methods}
    reference = json.loads(REFERENCE_PATH.read_text())["methods"]
    missing_reference = methods - set(reference)
    if missing_reference:
        raise ValueError(f"Missing paper-reported reference values: {sorted(missing_reference)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for filename, rows in TABLES.items():
        output = output_dir / filename
        fieldnames = [
            "method",
            "artifact_id",
            "seeds",
            "tasks",
            "eval_episodes",
            "macro_success_rate",
            "ci_low",
            "ci_high",
            "paper_reported_success_rate",
            "reproduction_minus_paper",
        ]
        is_table2 = filename == "table2_libero_goal.csv"
        if is_table2:
            fieldnames.extend(
                [
                    "multi_stage_success_rate",
                    "paper_reported_multi_stage_success_rate",
                    "stage_error",
                    "paper_reported_stage_error",
                    "unresolved_metrics_reason",
                ]
            )
        fieldnames.append("bootstrap_samples")
        with output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for label, method in rows:
                item = loaded[method]
                row = {
                    "method": label,
                    "artifact_id": method,
                    "seeds": len(item["seeds"]),
                    "tasks": len(item["tasks"]),
                    "eval_episodes": item["eval_episodes"],
                    "macro_success_rate": f"{float(item['macro_success_rate']):.6f}",
                    "ci_low": f"{float(item['ci_low']):.6f}",
                    "ci_high": f"{float(item['ci_high']):.6f}",
                    "paper_reported_success_rate": f"{float(reference[method]['avg_sr']) / 100.0:.6f}",
                    "reproduction_minus_paper": (
                        f"{float(item['macro_success_rate']) - float(reference[method]['avg_sr']) / 100.0:.6f}"
                    ),
                    "bootstrap_samples": item["bootstrap_samples"],
                }
                if is_table2:
                    row.update(
                        {
                            "multi_stage_success_rate": "",
                            "paper_reported_multi_stage_success_rate": (
                                f"{float(reference[method]['multi_stage_sr']) / 100.0:.6f}"
                            ),
                            "stage_error": "",
                            "paper_reported_stage_error": f"{float(reference[method]['stage_error']):.6f}",
                            "unresolved_metrics_reason": (
                                "PDF does not enumerate the multi-stage task subset or define stage error; "
                                "no rollout oracle-stage artifact was supplied"
                            ),
                        }
                    )
                writer.writerow(row)
        outputs.append(output)

    # Figure 5 uses the five Table-2 methods and reports each task separately.
    figure5 = output_dir / "figure5_per_task_libero_goal.csv"
    with figure5.open("w", newline="") as handle:
        fieldnames = [
            "method",
            "artifact_id",
            "task_id",
            "task",
            "seeds",
            "eval_episodes",
            "success_rate",
            "ci_low",
            "ci_high",
            "bootstrap_samples",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for label, method in TABLES["table2_libero_goal.csv"]:
            item = loaded[method]
            per_task = item.get("per_task", {})
            if set(per_task) != {str(task) for task in range(10)}:
                raise ValueError(f"{method}: missing strict per-task aggregates")
            for task_id in range(10):
                task = per_task[str(task_id)]
                writer.writerow(
                    {
                        "method": label,
                        "artifact_id": method,
                        "task_id": task_id,
                        "task": task["task"],
                        "seeds": len(item["seeds"]),
                        "eval_episodes": task["eval_episodes"],
                        "success_rate": f"{float(task['success_rate']):.6f}",
                        "ci_low": f"{float(task['ci_low']):.6f}",
                        "ci_high": f"{float(task['ci_high']):.6f}",
                        "bootstrap_samples": item["bootstrap_samples"],
                    }
                )
    outputs.append(figure5)
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("paper/results"))
    parser.add_argument("--output-dir", type=Path, default=Path("paper/results"))
    args = parser.parse_args()
    outputs = build(args.results_dir, args.output_dir)
    for output in outputs:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
