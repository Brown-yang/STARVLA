"""Offline stage annotation helpers for stage-normalized VLA training.

The idea document uses Video-LLM outputs as offline supervision:

    {(K_i, t_i_start, t_i_end, evidence_i, confidence_i)}.

This file turns those records into fast per-step lookup utilities that can be
used by LeRobot datasets without changing their core sample schema.
"""

from __future__ import annotations

import json
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional


@dataclass(frozen=True)
class StageAnnotation:
    """A semantic stage segment aligned to one robot trajectory."""

    trajectory_id: int | str
    start: int
    end: int
    stage_id: int
    stage_name: str
    confidence: float = 1.0
    evidence: str | None = None


def _flatten_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten episode-level records with nested stage segments."""

    flattened = []
    inherited_keys = ("dataset", "dataset_name", "data_name", "trajectory_id", "episode_index", "episode_id", "traj_id")
    for record in records:
        nested = None
        for key in ("segments", "stages", "annotations"):
            if isinstance(record.get(key), list):
                nested = record[key]
                break
        if nested is None:
            flattened.append(record)
            continue

        inherited = {key: record[key] for key in inherited_keys if key in record}
        for segment in nested:
            if isinstance(segment, dict):
                flattened.append({**inherited, **segment})
    return flattened


def _read_records(path: Path) -> list[dict[str, Any]]:
    if path.is_dir():
        for rel_path in ("meta/episodes.jsonl", "meta/episodes.json", "episodes.jsonl", "episodes.json"):
            candidate = path / rel_path
            if candidate.exists():
                return _read_records(candidate)
        parquet_candidates = sorted((path / "meta" / "episodes").glob("*/*.parquet"))
        if parquet_candidates:
            records: list[dict[str, Any]] = []
            try:
                import pandas as pd
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "Reading LeRobot v3 parquet episode metadata requires pandas."
                ) from exc
            for candidate in parquet_candidates:
                records.extend(pd.read_parquet(candidate).to_dict(orient="records"))
            return records
        raise ValueError(f"Unable to find LeRobot episode metadata under {path}")

    if path.suffix.lower() == ".jsonl":
        records = []
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return _flatten_records(records)

    with open(path, "r") as f:
        payload = json.load(f)
    if isinstance(payload, list):
        return _flatten_records(payload)
    if isinstance(payload, dict):
        for key in ("annotations", "stages", "segments", "trajectories", "episodes"):
            if isinstance(payload.get(key), list):
                return _flatten_records(payload[key])
    raise ValueError(f"Unsupported stage annotation format in {path}")


def _first_present(record: dict[str, Any], keys: Iterable[str], default: Any = None) -> Any:
    for key in keys:
        if key in record:
            return record[key]
    return default


def _first_present_item(record: dict[str, Any], keys: Iterable[str]) -> tuple[str | None, Any]:
    for key in keys:
        if key in record:
            return key, record[key]
    return None, None


class StageAnnotationIndex:
    """Index Video-LLM stage segments by trajectory and step."""

    def __init__(
        self,
        records: Iterable[dict[str, Any]],
        *,
        dataset_name: str | None = None,
        stage_name_to_id: Optional[dict[str, int]] = None,
        confidence_threshold: float = 0.0,
        merge_short_stages: int = 0,
        smooth_label_flips: int = 0,
        video_fps: float | None = None,
        timestamp_unit: str = "seconds",
    ) -> None:
        self.dataset_name = dataset_name
        self.stage_name_to_id = dict(stage_name_to_id or {})
        self.confidence_threshold = float(confidence_threshold)
        self.merge_short_stages = int(merge_short_stages or 0)
        self.smooth_label_flips = int(smooth_label_flips or 0)
        self.video_fps = float(video_fps) if video_fps is not None else None
        self.timestamp_unit = str(timestamp_unit)
        self._by_traj: dict[str, list[StageAnnotation]] = {}

        parsed = [self._parse_record(record) for record in records if self._record_matches_dataset(record)]
        parsed = [ann for ann in parsed if ann is not None and ann.confidence >= self.confidence_threshold]
        for ann in self._smooth_isolated_flips(self._merge_short(parsed)):
            self._by_traj.setdefault(str(ann.trajectory_id), []).append(ann)

        for annotations in self._by_traj.values():
            annotations.sort(key=lambda x: (x.start, x.end))

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        dataset_name: str | None = None,
        stage_name_to_id: Optional[dict[str, int]] = None,
        confidence_threshold: float = 0.0,
        merge_short_stages: int = 0,
        smooth_label_flips: int = 0,
        video_fps: float | None = None,
        timestamp_unit: str = "seconds",
    ) -> "StageAnnotationIndex":
        return cls(
            _read_records(Path(path)),
            dataset_name=dataset_name,
            stage_name_to_id=stage_name_to_id,
            confidence_threshold=confidence_threshold,
            merge_short_stages=merge_short_stages,
            smooth_label_flips=smooth_label_flips,
            video_fps=video_fps,
            timestamp_unit=timestamp_unit,
        )

    def _record_matches_dataset(self, record: dict[str, Any]) -> bool:
        if self.dataset_name is None:
            return True
        record_dataset = _first_present(record, ("dataset", "dataset_name", "data_name"), None)
        return record_dataset is None or str(record_dataset) == str(self.dataset_name)

    def _parse_record(self, record: dict[str, Any]) -> StageAnnotation | None:
        trajectory_id = _first_present(record, ("trajectory_id", "episode_index", "episode_id", "traj_id"), None)
        if trajectory_id is None:
            return None

        start_key, start = _first_present_item(
            record, ("start", "start_index", "t_start", "timestamp_start", "start_time")
        )
        end_key, end = _first_present_item(
            record, ("end", "end_index", "t_end", "timestamp_end", "end_time", "boundary_index")
        )
        if start is None or end is None:
            return None

        stage_name = str(_first_present(record, ("stage_name", "stage", "K", "label"), "stage"))
        stage_id = _first_present(record, ("stage_id", "stage_index", "K_id", "label_id"), None)
        if stage_id is None:
            if stage_name not in self.stage_name_to_id:
                self.stage_name_to_id[stage_name] = len(self.stage_name_to_id)
            stage_id = self.stage_name_to_id[stage_name]

        confidence = float(_first_present(record, ("confidence", "score", "c"), 1.0))
        evidence = _first_present(record, ("evidence", "e", "description"), None)
        start_i = self._step_index(start, start_key)
        end_i = self._step_index(end, end_key)
        if end_i < start_i:
            start_i, end_i = end_i, start_i

        return StageAnnotation(
            trajectory_id=trajectory_id,
            start=start_i,
            end=end_i,
            stage_id=int(stage_id),
            stage_name=stage_name,
            confidence=confidence,
            evidence=evidence,
        )

    def _step_index(self, value: Any, key: str | None) -> int:
        is_timestamp = key in {"timestamp_start", "timestamp_end", "start_time", "end_time"}
        numeric = float(value)
        if not is_timestamp:
            return int(round(numeric))
        if self.video_fps is None or self.video_fps <= 0:
            raise ValueError(
                f"{key} is a timestamp, but video_fps was not provided; "
                "pass --video-fps to align video time with robot trajectory indices."
            )
        if self.timestamp_unit == "milliseconds":
            numeric /= 1000.0
        elif self.timestamp_unit != "seconds":
            raise ValueError(f"Unsupported timestamp_unit={self.timestamp_unit!r}.")
        return int(round(numeric * self.video_fps))

    def _merge_short(self, annotations: list[StageAnnotation]) -> list[StageAnnotation]:
        if self.merge_short_stages <= 0 or len(annotations) <= 1:
            return annotations

        grouped: dict[str, list[StageAnnotation]] = {}
        for ann in annotations:
            grouped.setdefault(str(ann.trajectory_id), []).append(ann)

        merged: list[StageAnnotation] = []
        for traj_annotations in grouped.values():
            traj_annotations.sort(key=lambda x: (x.start, x.end))
            for ann in traj_annotations:
                if not merged or str(merged[-1].trajectory_id) != str(ann.trajectory_id):
                    merged.append(ann)
                    continue
                if ann.end - ann.start + 1 >= self.merge_short_stages:
                    merged.append(ann)
                    continue
                prev = merged[-1]
                merged[-1] = StageAnnotation(
                    trajectory_id=prev.trajectory_id,
                    start=prev.start,
                    end=max(prev.end, ann.end),
                    stage_id=prev.stage_id,
                    stage_name=prev.stage_name,
                    confidence=min(prev.confidence, ann.confidence),
                    evidence=prev.evidence,
                )
        return merged

    def _smooth_isolated_flips(self, annotations: list[StageAnnotation]) -> list[StageAnnotation]:
        """Collapse short A-B-A label flips into one A segment."""
        if self.smooth_label_flips <= 0:
            return annotations
        grouped: dict[str, list[StageAnnotation]] = {}
        for ann in annotations:
            grouped.setdefault(str(ann.trajectory_id), []).append(ann)

        smoothed: list[StageAnnotation] = []
        for trajectory in grouped.values():
            trajectory.sort(key=lambda x: (x.start, x.end))
            idx = 0
            while idx < len(trajectory):
                if idx + 2 < len(trajectory):
                    left, middle, right = trajectory[idx : idx + 3]
                    middle_len = middle.end - middle.start + 1
                    if (
                        left.stage_id == right.stage_id
                        and middle.stage_id != left.stage_id
                        and middle_len <= self.smooth_label_flips
                        and middle.start <= left.end + 1
                        and right.start <= middle.end + 1
                    ):
                        smoothed.append(
                            StageAnnotation(
                                trajectory_id=left.trajectory_id,
                                start=left.start,
                                end=right.end,
                                stage_id=left.stage_id,
                                stage_name=left.stage_name,
                                confidence=min(left.confidence, middle.confidence, right.confidence),
                                evidence=left.evidence,
                            )
                        )
                        idx += 3
                        continue
                smoothed.append(trajectory[idx])
                idx += 1
        return smoothed

    def lookup(self, trajectory_id: int | str, step: int) -> StageAnnotation | None:
        annotations = self._by_traj.get(str(trajectory_id), [])
        step = int(step)
        for ann in annotations:
            if ann.start <= step <= ann.end:
                return ann
        return None

    def matched_steps(self, steps, lengths, max_horizon):
        """Select frames with both a real t+H and an annotated, in-episode endpoint."""
        eligible = []
        for trajectory_id, step in steps:
            length = lengths[trajectory_id]
            if step + max_horizon < length:
                segment = self.lookup(trajectory_id, step)
                if segment is not None and segment.end < length:
                    eligible.append((trajectory_id, step))
        return eligible

    def to_sample_fields(self, trajectory_id: int | str, step: int) -> dict[str, Any]:
        ann = self.lookup(trajectory_id, step)
        if ann is None:
            return {}
        return {
            "stage_id": ann.stage_id,
            "stage_name": ann.stage_name,
            "stage_start_index": ann.start,
            "stage_end_index": ann.end,
            "stage_confidence": ann.confidence,
        }

    def annotations(self) -> list[StageAnnotation]:
        out = []
        for trajectory_annotations in self._by_traj.values():
            out.extend(trajectory_annotations)
        return sorted(out, key=lambda x: (str(x.trajectory_id), x.start, x.end))

    def summary(self) -> dict[str, Any]:
        annotations = self.annotations()
        stage_counts: dict[str, int] = {}
        total_frames = 0
        for ann in annotations:
            stage_counts[ann.stage_name] = stage_counts.get(ann.stage_name, 0) + 1
            total_frames += max(0, ann.end - ann.start + 1)
        return {
            "num_trajectories": len(self._by_traj),
            "num_segments": len(annotations),
            "covered_steps": total_frames,
            "stage_counts": stage_counts,
            "stage_name_to_id": self.stage_name_to_id,
        }


def parse_stage_map(items: Iterable[str] | None) -> dict[str, int]:
    """Parse CLI stage map items like ``approach=0``."""

    out: dict[str, int] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Invalid stage map item {item!r}; expected NAME=ID.")
        name, value = item.split("=", 1)
        out[name.strip()] = int(value)
    return out


def write_canonical_jsonl(
    annotations: Iterable[StageAnnotation],
    output_path: str | Path,
    dataset_name: str = None,
    *,
    append: bool = False,
):
    """Write canonical stage annotations consumed by the LeRobot dataloader."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for ann in annotations:
        record = {
            "trajectory_id": ann.trajectory_id,
            "start": ann.start,
            "end": ann.end,
            "stage_id": ann.stage_id,
            "stage": ann.stage_name,
            "confidence": ann.confidence,
        }
        if dataset_name is not None:
            record["dataset"] = dataset_name
        if ann.evidence is not None:
            record["evidence"] = ann.evidence
        lines.append(json.dumps(record, ensure_ascii=False) + "\n")
    with open(output_path, "a" if append else "w") as f:
        f.write("".join(lines))


def _trajectory_id_from_record(record: dict[str, Any]) -> int | str | None:
    return _first_present(record, ("trajectory_id", "episode_index", "episode_id", "traj_id"), None)


def _trajectory_length_from_record(record: dict[str, Any]) -> int | None:
    length = _first_present(record, ("length", "num_steps", "episode_length", "trajectory_length", "frames"), None)
    if length is not None:
        return max(0, int(round(float(length))))

    end = _first_present(record, ("end", "end_index", "t_end", "timestamp_end", "boundary_index"), None)
    if end is not None:
        return max(0, int(round(float(end))) + 1)
    return None


def trajectory_lengths_from_records(
    records: Iterable[dict[str, Any]],
    *,
    dataset_name: str | None = None,
) -> dict[str, tuple[int | str, int]]:
    """Extract trajectory lengths from simple JSON/JSONL metadata records."""

    lengths: dict[str, tuple[int | str, int]] = {}
    for record in records:
        if dataset_name is not None:
            record_dataset = _first_present(record, ("dataset", "dataset_name", "data_name"), None)
            if record_dataset is not None and str(record_dataset) != str(dataset_name):
                continue

        trajectory_id = _trajectory_id_from_record(record)
        length = _trajectory_length_from_record(record)
        if trajectory_id is None or length is None:
            continue

        key = str(trajectory_id)
        previous = lengths.get(key)
        if previous is None or length > previous[1]:
            lengths[key] = (trajectory_id, length)
    return lengths


def _stage_sequence(
    *,
    stage_name_to_id: dict[str, int],
    stage_names: Iterable[str] | None = None,
    num_stages: int = 0,
    default_names: list[str] | None = None,
) -> list[tuple[int, str]]:
    names = [name.strip() for name in stage_names or [] if name.strip()]
    if not names and stage_name_to_id:
        return [(stage_id, name) for name, stage_id in sorted(stage_name_to_id.items(), key=lambda item: item[1])]
    if not names:
        if default_names:
            names = list(default_names)
        else:
            names = [f"stage_{idx}" for idx in range(max(1, int(num_stages or 1)))]

    sequence = []
    for idx, name in enumerate(names):
        sequence.append((int(stage_name_to_id.get(name, idx)), name))
    return sequence


def _partition_indices(length: int, parts: int, ratios: Iterable[float] | None = None) -> list[tuple[int, int]]:
    if length <= 0:
        return []
    parts = max(1, int(parts))
    ratios = list(ratios or [])
    if ratios:
        if len(ratios) != parts:
            raise ValueError(f"Expected {parts} ratios, got {len(ratios)}.")
        total = sum(max(0.0, float(ratio)) for ratio in ratios)
        if total <= 0:
            raise ValueError("Partition ratios must sum to a positive value.")
        boundaries = [0]
        running = 0.0
        for ratio in ratios[:-1]:
            running += max(0.0, float(ratio)) / total
            boundaries.append(int(round(running * length)))
        boundaries.append(length)
    else:
        boundaries = [int(round(idx * length / parts)) for idx in range(parts + 1)]

    ranges = []
    for idx in range(parts):
        start = max(0, min(length - 1, boundaries[idx]))
        end_exclusive = max(boundaries[idx + 1], boundaries[idx] + 1)
        end = max(start, min(length - 1, end_exclusive - 1))
        ranges.append((start, end))
    return ranges


def generate_partition_annotations(
    trajectory_lengths: dict[str, tuple[int | str, int]],
    *,
    stage_sequence: list[tuple[int, str]],
    ratios: Iterable[float] | None = None,
    confidence: float = 1.0,
    evidence_prefix: str = "generated",
) -> list[StageAnnotation]:
    """Generate deterministic uniform/coarse stage-source baselines."""

    annotations: list[StageAnnotation] = []
    for key in sorted(trajectory_lengths.keys()):
        trajectory_id, length = trajectory_lengths[key]
        ranges = _partition_indices(length, len(stage_sequence), ratios=ratios)
        for (stage_id, stage_name), (start, end) in zip(stage_sequence, ranges):
            annotations.append(
                StageAnnotation(
                    trajectory_id=trajectory_id,
                    start=start,
                    end=end,
                    stage_id=stage_id,
                    stage_name=stage_name,
                    confidence=confidence,
                    evidence=f"{evidence_prefix} partition over trajectory length {length}",
                )
            )
    return annotations


def write_trajectory_lengths_json(
    trajectory_lengths: dict[str, tuple[int | str, int]],
    output_path: str | Path,
    *,
    dataset_name: str | None = None,
) -> None:
    """Write trajectory-length metadata consumed by uniform/coarse generators."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for key in sorted(trajectory_lengths.keys()):
        trajectory_id, length = trajectory_lengths[key]
        record = {
            "trajectory_id": trajectory_id,
            "num_steps": int(length),
        }
        if dataset_name is not None:
            record["dataset"] = dataset_name
        records.append(record)
    with open(output_path, "w") as f:
        json.dump({"trajectories": records}, f, indent=2, ensure_ascii=False)


def validate_non_overlapping(annotations: Iterable[StageAnnotation]) -> list[str]:
    """Return human-readable overlap/order errors."""

    errors = []
    by_traj: dict[str, list[StageAnnotation]] = {}
    for ann in annotations:
        by_traj.setdefault(str(ann.trajectory_id), []).append(ann)

    for trajectory_id, traj_annotations in by_traj.items():
        traj_annotations.sort(key=lambda x: (x.start, x.end))
        previous_end = None
        for ann in traj_annotations:
            if ann.start < 0 or ann.end < 0:
                errors.append(f"trajectory {trajectory_id}: negative range {ann.start}-{ann.end}")
            if ann.end < ann.start:
                errors.append(f"trajectory {trajectory_id}: inverted range {ann.start}-{ann.end}")
            if previous_end is not None and ann.start <= previous_end:
                errors.append(
                    f"trajectory {trajectory_id}: overlapping stage starting at {ann.start} "
                    f"after previous end {previous_end}"
                )
            previous_end = ann.end
    return errors


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert Video-LLM stage outputs to StarVLA stage annotations.")
    parser.add_argument(
        "--source",
        choices=("videollm", "uniform", "coarse", "lengths"),
        default="videollm",
        help=(
            "Annotation source. `videollm` converts existing segments; `uniform` "
            "and `coarse` generate stage-source ablation baselines from trajectory lengths; "
            "`lengths` exports trajectory-length metadata from LeRobot episode metadata."
        ),
    )
    parser.add_argument(
        "--input",
        required=True,
        help=(
            "Input JSON/JSONL stage records, trajectory-length metadata, LeRobot episodes metadata, "
            "or a LeRobot dataset directory."
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output canonical JSONL path, usually meta/stage_annotations.jsonl.",
    )
    parser.add_argument("--dataset-name", default=None, help="Optional dataset name to filter and write into records.")
    parser.add_argument(
        "--stage-map",
        action="append",
        default=[],
        help="Stage name mapping item, e.g. --stage-map approach=0 --stage-map grasp=2.",
    )
    parser.add_argument("--confidence-threshold", type=float, default=0.0)
    parser.add_argument("--merge-short-stages", type=int, default=0)
    parser.add_argument(
        "--smooth-label-flips",
        type=int,
        default=0,
        help="Collapse contiguous A-B-A flips when the middle segment has at most this many steps.",
    )
    parser.add_argument(
        "--video-fps",
        type=float,
        default=None,
        help="Required when input boundaries use timestamp_start/timestamp_end or start_time/end_time.",
    )
    parser.add_argument("--timestamp-unit", choices=("seconds", "milliseconds"), default="seconds")
    parser.add_argument(
        "--stage-name",
        action="append",
        default=[],
        help="Stage name for generated uniform/coarse baselines; repeat to define order.",
    )
    parser.add_argument(
        "--num-stages",
        type=int,
        default=6,
        help="Number of generated uniform stages when neither --stage-map nor --stage-name is provided.",
    )
    parser.add_argument(
        "--coarse-ratio",
        action="append",
        type=float,
        default=[],
        help="Optional coarse partition ratio; repeat once per coarse stage, e.g. 0.4 0.4 0.2.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate and print summary without writing output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    stage_name_to_id = parse_stage_map(args.stage_map)
    if args.source == "videollm":
        index = StageAnnotationIndex.from_path(
            args.input,
            dataset_name=args.dataset_name,
            stage_name_to_id=stage_name_to_id,
            confidence_threshold=args.confidence_threshold,
            merge_short_stages=args.merge_short_stages,
            smooth_label_flips=args.smooth_label_flips,
            video_fps=args.video_fps,
            timestamp_unit=args.timestamp_unit,
        )
        annotations = index.annotations()
        summary = index.summary()
    elif args.source == "lengths":
        raw_records = _read_records(Path(args.input))
        trajectory_lengths = trajectory_lengths_from_records(raw_records, dataset_name=args.dataset_name)
        summary = {
            "num_trajectories": len(trajectory_lengths),
            "total_steps": sum(length for _, length in trajectory_lengths.values()),
            "dataset": args.dataset_name,
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if not args.validate_only:
            write_trajectory_lengths_json(trajectory_lengths, args.output, dataset_name=args.dataset_name)
            print(f"Wrote {len(trajectory_lengths)} trajectory lengths to {args.output}")
        return 0
    else:
        raw_records = _read_records(Path(args.input))
        trajectory_lengths = trajectory_lengths_from_records(raw_records, dataset_name=args.dataset_name)
        default_names = ["move", "interact", "release"] if args.source == "coarse" else None
        sequence = _stage_sequence(
            stage_name_to_id=stage_name_to_id,
            stage_names=args.stage_name,
            num_stages=args.num_stages,
            default_names=default_names,
        )
        annotations = generate_partition_annotations(
            trajectory_lengths,
            stage_sequence=sequence,
            ratios=args.coarse_ratio if args.source == "coarse" and args.coarse_ratio else None,
            evidence_prefix=args.source,
        )
        summary = StageAnnotationIndex(
            [ann.__dict__ for ann in annotations],
            dataset_name=args.dataset_name,
            stage_name_to_id=stage_name_to_id,
        ).summary()
    errors = validate_non_overlapping(annotations)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 2
    if not args.validate_only:
        write_canonical_jsonl(annotations, args.output, dataset_name=args.dataset_name)
        print(f"Wrote {len(annotations)} stage annotations to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
