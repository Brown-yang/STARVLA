#!/usr/bin/env python3
"""Fail-closed coverage audit for the formal LIBERO-Goal LeRobot input."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def jsonl(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {path}:{number}") from exc
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    meta = args.dataset_root / "meta"
    info = json.loads((meta / "info.json").read_text())
    episodes = jsonl(meta / "episodes.jsonl")
    tasks = jsonl(meta / "tasks.jsonl")
    annotations = jsonl(args.annotations)

    expected_ids = {int(row["episode_index"]) for row in episodes}
    if expected_ids != set(range(len(episodes))):
        raise ValueError("episode indices are not contiguous")
    if len(episodes) != int(info["total_episodes"]):
        raise ValueError("episode count disagrees with info.json")
    if sum(int(row["length"]) for row in episodes) != int(info["total_frames"]):
        raise ValueError("frame count disagrees with info.json")
    if len(tasks) != int(info["total_tasks"]):
        raise ValueError("task count disagrees with info.json")

    by_trajectory: dict[int, list[dict]] = defaultdict(list)
    for row in annotations:
        by_trajectory[int(row["trajectory_id"])].append(row)
    if set(by_trajectory) != expected_ids:
        missing = sorted(expected_ids - set(by_trajectory))
        extra = sorted(set(by_trajectory) - expected_ids)
        raise ValueError(f"annotation trajectory mismatch: missing={missing}, extra={extra}")

    episode_by_id = {int(row["episode_index"]): row for row in episodes}
    covered_steps = 0
    stage_counts = Counter()
    for trajectory_id, segments in by_trajectory.items():
        segments.sort(key=lambda row: int(row["start"]))
        cursor = 0
        for segment in segments:
            start, end = int(segment["start"]), int(segment["end"])
            if start != cursor or end < start:
                raise ValueError(
                    f"non-contiguous annotations for trajectory {trajectory_id}: "
                    f"expected start {cursor}, got [{start}, {end}]"
                )
            cursor = end + 1
            covered_steps += end - start + 1
            stage_counts[str(segment["stage"])] += end - start + 1
        expected_length = int(episode_by_id[trajectory_id]["length"])
        if cursor != expected_length:
            raise ValueError(
                f"trajectory {trajectory_id} coverage={cursor}, expected={expected_length}"
            )

    task_episode_counts = Counter(row["tasks"][0] for row in episodes)
    payload = {
        "status": "passed",
        "dataset_root": str(args.dataset_root),
        "annotations": str(args.annotations),
        "episodes": len(episodes),
        "tasks": len(tasks),
        "frames": int(info["total_frames"]),
        "annotation_segments": len(annotations),
        "annotated_trajectories": len(by_trajectory),
        "covered_steps": covered_steps,
        "task_episode_counts": dict(sorted(task_episode_counts.items())),
        "stage_step_counts": dict(sorted(stage_counts.items())),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
