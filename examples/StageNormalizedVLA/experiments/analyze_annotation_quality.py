"""Summarize Video-LLM stage annotation quality.

This consumes canonical stage annotations produced by
``starVLA/dataloader/stage_annotations.py`` and writes rows matching
``results_schema/annotation_quality.csv``.  If oracle annotations are provided,
it also computes a simple per-step agreement score.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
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
    spec = importlib.util.spec_from_file_location("_stage_annotations_for_analysis", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


stage_annotations = _load_stage_annotations_module()


def _step_labels(index) -> dict[tuple[str, int], str]:
    labels = {}
    for ann in index.annotations():
        for step in range(int(ann.start), int(ann.end) + 1):
            labels[(str(ann.trajectory_id), step)] = str(ann.stage_id)
    return labels


def agreement_with_oracle(pred_index, oracle_index) -> float:
    pred = _step_labels(pred_index)
    oracle = _step_labels(oracle_index)
    keys = sorted(set(pred) & set(oracle))
    if not keys:
        return 0.0
    return sum(1 for key in keys if pred[key] == oracle[key]) / len(keys)


def summarize_annotation_quality(
    *,
    annotations_path: str | Path,
    dataset: str = "",
    annotation_source: str = "videollm",
    confidence_threshold: float = 0.0,
    oracle_path: str | Path | None = None,
) -> dict[str, Any]:
    all_index = stage_annotations.StageAnnotationIndex.from_path(
        annotations_path,
        dataset_name=dataset or None,
        confidence_threshold=0.0,
    )
    filtered_index = stage_annotations.StageAnnotationIndex.from_path(
        annotations_path,
        dataset_name=dataset or None,
        confidence_threshold=confidence_threshold,
    )
    summary = filtered_index.summary()
    all_summary = all_index.summary()

    agreement = ""
    if oracle_path is not None:
        oracle_index = stage_annotations.StageAnnotationIndex.from_path(
            oracle_path,
            dataset_name=dataset or None,
            confidence_threshold=0.0,
        )
        agreement = f"{agreement_with_oracle(filtered_index, oracle_index):.6f}"

    return {
        "annotation_source": annotation_source,
        "dataset": dataset,
        "trajectories": summary["num_trajectories"],
        "segments": summary["num_segments"],
        "covered_steps": summary["covered_steps"],
        "filtered_segments": all_summary["num_segments"] - summary["num_segments"],
        "confidence_threshold": confidence_threshold,
        "agreement_with_oracle": agreement,
        "artifact_path": str(annotations_path),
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
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", default="paper/results/annotation_quality.csv")
    parser.add_argument("--dataset", default="")
    parser.add_argument("--annotation-source", default="videollm")
    parser.add_argument("--confidence-threshold", type=float, default=0.0)
    parser.add_argument("--oracle", default=None)
    args = parser.parse_args(argv)

    row = summarize_annotation_quality(
        annotations_path=args.annotations,
        dataset=args.dataset,
        annotation_source=args.annotation_source,
        confidence_threshold=args.confidence_threshold,
        oracle_path=args.oracle,
    )
    write_rows([row], args.output)
    print(f"Wrote annotation-quality summary to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
