"""Analyze online predicted-stage rollout logs.

This script compares rollout records containing ``predicted_stage_id`` against
oracle/offline stage annotations and writes a row compatible with
``results_schema/annotation_quality.csv``.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any


ANNOTATION_QUALITY_COLUMNS = [
    "annotation_source",
    "dataset",
    "trajectories",
    "segments",
    "covered_steps",
    "filtered_segments",
    "confidence_threshold",
    "agreement_with_oracle",
    "artifact_path",
]


def _load_stage_annotations_module():
    root = Path(__file__).resolve().parents[3]
    path = root / "starVLA" / "dataloader" / "stage_annotations.py"
    spec = importlib.util.spec_from_file_location("_stage_annotations_for_tracker_rollout", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


stage_annotations = _load_stage_annotations_module()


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
    if path.suffix.lower() == ".json":
        with open(path, "r") as f:
            payload = json.load(f)
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict):
            for key in ("rows", "rollouts", "records", "steps"):
                if isinstance(payload.get(key), list):
                    return payload[key]
            return [payload]
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def _first(row: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return default


def _oracle_lookup(oracle_path: str | Path, dataset: str = ""):
    return stage_annotations.StageAnnotationIndex.from_path(
        oracle_path,
        dataset_name=dataset or None,
        confidence_threshold=0.0,
    )


def summarize_stage_tracker_rollout(
    *,
    rollout_path: str | Path,
    oracle_path: str | Path,
    dataset: str = "",
    annotation_source: str = "predicted_stage_tracker",
) -> dict[str, Any]:
    rows = _read_rows(rollout_path)
    oracle = _oracle_lookup(oracle_path, dataset=dataset)

    total = 0
    matched = 0
    trajectories = set()
    predicted_segments = 0
    previous_key = None
    previous_label = None

    for row in rows:
        trajectory_id = _first(row, ("trajectory_id", "episode_index", "episode_id", "traj_id"))
        step = _first(row, ("step", "base_index", "t", "frame_index", "step_index"))
        predicted = _first(row, ("predicted_stage_id", "stage_id", "pred_stage_id"))
        if trajectory_id is None or step is None or predicted is None:
            continue

        trajectory_key = str(trajectory_id)
        step_i = int(float(step))
        predicted_label = str(int(float(predicted)))
        oracle_ann = oracle.lookup(trajectory_id, step_i)
        if oracle_ann is None:
            continue

        trajectories.add(trajectory_key)
        total += 1
        if str(oracle_ann.stage_id) == predicted_label:
            matched += 1

        segment_key = (trajectory_key, predicted_label)
        if previous_key != trajectory_key or previous_label != predicted_label:
            predicted_segments += 1
        previous_key = segment_key[0]
        previous_label = segment_key[1]

    if total == 0:
        raise ValueError(
            "No rollout steps aligned with the supplied oracle annotations. "
            "Simulator episode IDs cannot be compared with training-demonstration "
            "IDs unless an explicit correspondence or simulator-side oracle is provided."
        )
    agreement = matched / total
    return {
        "annotation_source": annotation_source,
        "dataset": dataset,
        "trajectories": len(trajectories),
        "segments": predicted_segments,
        "covered_steps": total,
        "filtered_segments": 0,
        "confidence_threshold": 0.0,
        "agreement_with_oracle": f"{agreement:.6f}",
        "artifact_path": f"{rollout_path};{oracle_path}",
    }


def write_rows(rows: list[dict[str, Any]], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ANNOTATION_QUALITY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in ANNOTATION_QUALITY_COLUMNS})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout", required=True)
    parser.add_argument("--oracle", required=True)
    parser.add_argument("--output", default="paper/results/annotation_quality.csv")
    parser.add_argument("--dataset", default="")
    parser.add_argument("--annotation-source", default="predicted_stage_tracker")
    args = parser.parse_args(argv)

    row = summarize_stage_tracker_rollout(
        rollout_path=args.rollout,
        oracle_path=args.oracle,
        dataset=args.dataset,
        annotation_source=args.annotation_source,
    )
    write_rows([row], args.output)
    print(f"Wrote stage-tracker rollout summary to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
