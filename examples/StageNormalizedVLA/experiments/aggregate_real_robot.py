"""Strictly aggregate physical DOBOT Nova2 trials for paper Table 1."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


TASKS = ("pick_and_place", "object_to_container")


def aggregate(rows: list[dict]) -> dict:
    valid = [row for row in rows if row.get("event") == "real_robot_trial"]
    keys = [(str(row.get("task")), int(row.get("trial_index", -1))) for row in valid]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate real-robot task/trial_index records")
    expected = {(task, trial) for task in TASKS for trial in range(10)}
    actual = set(keys)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"Expected two tasks x 10 trials; missing={missing}, extra={extra}")

    for row in valid:
        if not isinstance(row.get("success"), bool):
            raise ValueError("Every real-robot success field must be a JSON boolean")
        stage_count = row.get("completed_stages")
        if isinstance(stage_count, bool) or not isinstance(stage_count, (int, float)):
            raise ValueError("Every completed_stages field must be numeric")
    checkpoint_hashes = {str(row.get("checkpoint_sha256", "")) for row in valid}
    if len(checkpoint_hashes) != 1 or not re.fullmatch(r"[0-9a-f]{64}", next(iter(checkpoint_hashes))):
        raise ValueError("All physical trials must use one valid lowercase checkpoint_sha256")
    checkpoint_sha256 = next(iter(checkpoint_hashes))

    by_task = {}
    for task in TASKS:
        task_rows = [row for row in valid if row["task"] == task]
        stages = [float(row["completed_stages"]) for row in task_rows]
        if any(stage < 0 or stage > 6 for stage in stages):
            raise ValueError(f"{task}: completed_stages must be in [0, 6]")
        successes = sum(bool(row["success"]) for row in task_rows)
        by_task[task] = {
            "trials": 10,
            "successes": successes,
            "success_rate": successes / 10,
            "avg_completed_stages": sum(stages) / 10,
        }
    total_successes = sum(item["successes"] for item in by_task.values())
    all_stages = [float(row["completed_stages"]) for row in valid]
    return {
        "status": "complete",
        "platform": "DOBOT Nova2",
        "checkpoint_sha256": checkpoint_sha256,
        "tasks": by_task,
        "overall": {
            "trials": 20,
            "successes": total_successes,
            "success_rate": total_successes / 20,
            "avg_completed_stages": sum(all_stages) / 20,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for line_number, line in enumerate(args.input.read_text(errors="ignore").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed physical-trial log at line {line_number}: {exc}") from exc
    result = aggregate(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
