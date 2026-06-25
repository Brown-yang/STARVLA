"""Offline Video/VLM stage annotation for Stage-Normalized VLA.

The CLI consumes a JSON/JSONL manifest with ``trajectory_id``, ``video_path``,
``instruction`` and ``num_steps``. It samples frames, asks an off-the-shelf
Hugging Face image-text model for semantic stages in normalized trajectory
coordinates, and writes the canonical JSONL consumed by ``stage_annotations``.

Model imports are lazy so parsing/alignment tests do not require model weights.
"""

from __future__ import annotations

import argparse
from io import BytesIO
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from starVLA.dataloader.stage_annotations import StageAnnotation, write_canonical_jsonl


DEFAULT_STAGES = ["approach", "contact", "grasp", "manipulate", "transfer", "release"]


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    payload = json.loads(path.read_text())
    if isinstance(payload, list):
        return payload
    for key in ("trajectories", "episodes", "records"):
        if isinstance(payload.get(key), list):
            return payload[key]
    raise ValueError(f"Unsupported manifest structure in {path}")


def extract_json_payload(text: str) -> Any:
    """Extract a JSON object/array from a model response without accepting prose."""
    text = text.strip()
    for opening, closing in (("[", "]"), ("{", "}")):
        start = text.find(opening)
        end = text.rfind(closing)
        if start >= 0 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("Video/VLM response does not contain valid JSON.")


def normalized_stages_to_annotations(
    payload: Any,
    *,
    trajectory_id: int | str,
    num_steps: int,
    stage_name_to_id: dict[str, int],
) -> list[StageAnnotation]:
    """Map normalized [0,1] stage boundaries to robot trajectory indices."""
    if isinstance(payload, dict):
        payload = payload.get("stages", payload.get("segments", payload.get("annotations")))
    if not isinstance(payload, list):
        raise ValueError("Video/VLM JSON must be a list or contain a `stages` list.")
    if not payload:
        raise ValueError("Video/VLM JSON contains no stage segments.")
    if num_steps <= 0:
        raise ValueError("num_steps must be positive.")

    annotations = []
    for idx, segment in enumerate(payload):
        if not isinstance(segment, dict):
            continue
        name = str(segment.get("stage", segment.get("stage_name", segment.get("label", f"stage_{idx}"))))
        if name not in stage_name_to_id:
            stage_name_to_id[name] = len(stage_name_to_id)
        start_fraction = float(
            segment.get("start_fraction", segment.get("progress_start", segment.get("start", 0.0)))
        )
        end_fraction = float(
            segment.get("end_fraction", segment.get("progress_end", segment.get("end", 1.0)))
        )
        start_fraction = min(1.0, max(0.0, start_fraction))
        end_fraction = min(1.0, max(0.0, end_fraction))
        if end_fraction < start_fraction:
            start_fraction, end_fraction = end_fraction, start_fraction
        start = min(num_steps - 1, int(round(start_fraction * (num_steps - 1))))
        end = min(num_steps - 1, int(round(end_fraction * (num_steps - 1))))
        annotations.append(
            StageAnnotation(
                trajectory_id=trajectory_id,
                start=start,
                end=max(start, end),
                stage_id=stage_name_to_id[name],
                stage_name=name,
                confidence=float(segment.get("confidence", 1.0)),
                evidence=segment.get("evidence", segment.get("description")),
            )
        )
    annotations.sort(key=lambda ann: (ann.start, ann.end))
    non_overlapping: list[StageAnnotation] = []
    for ann in annotations:
        # A stage segmentation is supervision over the whole demonstration.
        # Close small model-produced gaps deterministically instead of leaving
        # uncovered robot steps that cannot receive a stage id.
        start = 0 if not non_overlapping else non_overlapping[-1].end + 1
        if start >= num_steps:
            continue
        non_overlapping.append(
            StageAnnotation(
                trajectory_id=ann.trajectory_id,
                start=start,
                end=max(start, ann.end),
                stage_id=ann.stage_id,
                stage_name=ann.stage_name,
                confidence=ann.confidence,
                evidence=ann.evidence,
            )
        )
    if non_overlapping:
        last = non_overlapping[-1]
        non_overlapping[-1] = StageAnnotation(
            trajectory_id=last.trajectory_id,
            start=last.start,
            end=num_steps - 1,
            stage_id=last.stage_id,
            stage_name=last.stage_name,
            confidence=last.confidence,
            evidence=last.evidence,
        )
    return non_overlapping


def sample_video_frames(video_path: str | Path, num_frames: int) -> list[Image.Image]:
    """Uniformly sample RGB frames with PyAV."""
    import av

    with av.open(str(video_path)) as container:
        frames = [frame.to_image().convert("RGB") for frame in container.decode(video=0)]
    if not frames:
        raise ValueError(f"No video frames decoded from {video_path}")
    indices = np.linspace(0, len(frames) - 1, min(num_frames, len(frames))).round().astype(int)
    return [frames[index] for index in indices]


def _decode_image_value(value: Any, *, parquet_path: Path) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(BytesIO(value["bytes"])).convert("RGB")
        if value.get("path"):
            image_path = Path(value["path"])
            if not image_path.is_absolute():
                image_path = parquet_path.parent / image_path
            return Image.open(image_path).convert("RGB")
    if isinstance(value, np.ndarray):
        return Image.fromarray(value).convert("RGB")
    raise ValueError(f"Unsupported parquet image value: {type(value).__name__}")


def sample_parquet_frames(
    parquet_path: str | Path,
    *,
    image_key: str,
    row_start: int,
    row_end: int,
    num_frames: int,
) -> list[Image.Image]:
    """Uniformly sample embedded LeRobot-v3 image rows from one parquet file."""
    import pandas as pd

    parquet_path = Path(parquet_path)
    frame = pd.read_parquet(parquet_path, columns=[image_key])
    row_start = max(0, int(row_start))
    row_end = min(len(frame), int(row_end))
    if row_end <= row_start:
        raise ValueError(f"Invalid parquet row range [{row_start}, {row_end}) for {parquet_path}")
    indices = np.linspace(
        row_start,
        row_end - 1,
        min(int(num_frames), row_end - row_start),
    ).round().astype(int)
    return [
        _decode_image_value(frame.iloc[index][image_key], parquet_path=parquet_path)
        for index in indices
    ]


def sample_manifest_frames(record: dict[str, Any], num_frames: int) -> list[Image.Image]:
    if record.get("video_path"):
        return sample_video_frames(record["video_path"], num_frames)
    if record.get("parquet_path"):
        return sample_parquet_frames(
            record["parquet_path"],
            image_key=str(record["image_key"]),
            row_start=int(record.get("row_start", 0)),
            row_end=int(record["row_end"]),
            num_frames=num_frames,
        )
    raise ValueError("Manifest record requires either video_path or parquet_path")


def build_prompt(instruction: str, stage_names: Iterable[str]) -> str:
    vocabulary = ", ".join(stage_names)
    return (
        "You are annotating a robot manipulation demonstration. "
        f"Task instruction: {instruction!r}. "
        f"Prefer semantic stages from this vocabulary: {vocabulary}. "
        "Segment the full demonstration into non-overlapping semantic stages. "
        "Return JSON only as {\"stages\": [{\"stage\": str, "
        "\"start_fraction\": float, \"end_fraction\": float, "
        "\"evidence\": str, \"confidence\": float}]}. "
        "Fractions must be in [0,1], ordered, and cover the demonstrated task."
    )


class HuggingFaceStageAnnotator:
    def __init__(self, model_name_or_path: str, *, max_new_tokens: int = 768) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name_or_path,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        ).eval()
        self.max_new_tokens = int(max_new_tokens)
        self.last_response = ""

    def annotate(
        self,
        frames: list[Image.Image],
        prompt: str,
        *,
        max_new_tokens: int | None = None,
    ) -> Any:
        content = [{"type": "image", "image": frame} for frame in frames]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=frames, padding=True, return_tensors="pt")
        inputs = inputs.to(self.model.device)
        with self.torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens or self.max_new_tokens),
                do_sample=False,
            )
        trimmed = generated[:, inputs["input_ids"].shape[1] :]
        response = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        self.last_response = response
        return extract_json_payload(response)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate offline semantic stage annotations with a Video/VLM.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True, help="Local path or Hugging Face model id.")
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Retries per trajectory; each retry doubles max-new-tokens and requests compact JSON.",
    )
    parser.add_argument("--stage-name", action="append", default=[])
    parser.add_argument("--timing-log", default=None, help="Optional per-trajectory annotation timing JSONL.")
    parser.add_argument(
        "--failure-log",
        default=None,
        help="Optional JSONL for trajectories that still fail after retries.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip trajectory ids already present in output and append each completed result immediately.",
    )
    return parser


def read_existing_output(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def completed_trajectory_ids(
    path: str | Path,
    trajectory_lengths: dict[str, int] | None = None,
) -> set[str]:
    grouped: dict[str, list[tuple[int, int]]] = {}
    for record in read_existing_output(path):
        trajectory_id = record.get("trajectory_id", record.get("episode_index"))
        if trajectory_id is not None:
            grouped.setdefault(str(trajectory_id), []).append(
                (int(record.get("start", 0)), int(record.get("end", -1)))
            )
    if trajectory_lengths is None:
        return set(grouped)

    completed = set()
    for trajectory_id, segments in grouped.items():
        expected_length = trajectory_lengths.get(trajectory_id)
        if expected_length is None or expected_length <= 0:
            continue
        cursor = 0
        for start, end in sorted(segments):
            if start > cursor:
                break
            cursor = max(cursor, end + 1)
        if cursor >= expected_length:
            completed.add(trajectory_id)
    return completed


def existing_stage_name_to_id(records: Iterable[dict[str, Any]]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    ids_to_names: dict[int, str] = {}
    for record in records:
        name = str(record.get("stage", record.get("stage_name", "")))
        if not name or "stage_id" not in record:
            continue
        stage_id = int(record["stage_id"])
        if name in mapping and mapping[name] != stage_id:
            raise ValueError(f"Stage {name!r} has conflicting ids in resumed output")
        if stage_id in ids_to_names and ids_to_names[stage_id] != name:
            raise ValueError(
                f"Stage id {stage_id} maps to both {ids_to_names[stage_id]!r} and {name!r}"
            )
        mapping[name] = stage_id
        ids_to_names[stage_id] = name
    return mapping


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    stages = args.stage_name or DEFAULT_STAGES
    stage_name_to_id = {name: idx for idx, name in enumerate(stages)}
    output_path = Path(args.output)
    manifest_records = read_manifest(args.manifest)
    trajectory_lengths = {
        str(record["trajectory_id"]): int(record["num_steps"])
        for record in manifest_records
    }
    completed = (
        completed_trajectory_ids(output_path, trajectory_lengths=trajectory_lengths)
        if args.resume
        else set()
    )
    if not args.resume:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("")
    else:
        existing_records = read_existing_output(output_path)
        retained_records = [
            record
            for record in existing_records
            if str(record.get("trajectory_id", record.get("episode_index"))) in completed
        ]
        # Remove incomplete trajectories before retrying them. This also makes
        # the stage-name mapping derive only from durable, complete records.
        if len(retained_records) != len(existing_records):
            output_path.write_text(
                "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in retained_records)
            )
        resumed_mapping = existing_stage_name_to_id(retained_records)
        for name, stage_id in resumed_mapping.items():
            if name in stage_name_to_id and stage_name_to_id[name] != stage_id:
                raise ValueError(f"Configured stage {name!r} conflicts with resumed id {stage_id}")
            stage_name_to_id[name] = stage_id
    records = [
        record for record in manifest_records
        if str(record["trajectory_id"]) not in completed
    ]
    if not records:
        print(f"No pending trajectories; output already covers {len(completed)} trajectories")
        return 0
    annotator = HuggingFaceStageAnnotator(args.model, max_new_tokens=args.max_new_tokens)
    written = 0
    failed = 0
    for record in records:
        started = time.perf_counter()
        prompt = build_prompt(str(record["instruction"]), stages)
        frames: list[Image.Image] = []
        payload = None
        trajectory_annotations: list[StageAnnotation] = []
        last_error: Exception | None = None
        attempts = 0
        for attempt in range(max(0, int(args.max_retries)) + 1):
            attempts = attempt + 1
            retry_prompt = prompt
            if attempt:
                retry_prompt += (
                    " A previous answer was invalid. Return compact valid JSON only, "
                    "without markdown or prose, and keep every evidence string under 12 words."
                )
            try:
                if not frames:
                    frames = sample_manifest_frames(record, args.num_frames)
                payload = annotator.annotate(
                    frames,
                    retry_prompt,
                    max_new_tokens=int(args.max_new_tokens) * (2**attempt),
                )
                # Validate and normalize inside the retry loop. Previously an
                # empty `stages` list was recorded as a successful annotation
                # with zero segments, leaving the trajectory permanently
                # incomplete while bypassing retries.
                trajectory_annotations = normalized_stages_to_annotations(
                    payload,
                    trajectory_id=record["trajectory_id"],
                    num_steps=int(record["num_steps"]),
                    stage_name_to_id=stage_name_to_id,
                )
                last_error = None
                break
            except Exception as exc:  # isolate model/format failures to one trajectory
                last_error = exc

        if last_error is not None:
            failed += 1
            failure_path = Path(
                args.failure_log
                or output_path.with_name(output_path.stem + "_failures.jsonl")
            )
            failure_path.parent.mkdir(parents=True, exist_ok=True)
            with open(failure_path, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "trajectory_id": record["trajectory_id"],
                            "error_type": type(last_error).__name__,
                            "error": str(last_error),
                            "attempts": attempts,
                            "last_response": annotator.last_response,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            if args.timing_log:
                timing_path = Path(args.timing_log)
                timing_path.parent.mkdir(parents=True, exist_ok=True)
                with open(timing_path, "a") as f:
                    f.write(
                        json.dumps(
                            {
                                "trajectory_id": record["trajectory_id"],
                                "stage_annotation_model": args.model,
                                "annotation_seconds": time.perf_counter() - started,
                                "num_sampled_frames": len(frames),
                                "num_segments": 0,
                                "attempts": attempts,
                                "success": False,
                            }
                        )
                        + "\n"
                    )
            continue

        write_canonical_jsonl(
            trajectory_annotations,
            output_path,
            dataset_name=args.dataset_name,
            append=True,
        )
        written += len(trajectory_annotations)
        if args.timing_log:
            timing_path = Path(args.timing_log)
            timing_path.parent.mkdir(parents=True, exist_ok=True)
            with open(timing_path, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "trajectory_id": record["trajectory_id"],
                            "stage_annotation_model": args.model,
                            "annotation_seconds": time.perf_counter() - started,
                            "num_sampled_frames": len(frames),
                            "num_segments": len(trajectory_annotations),
                            "attempts": attempts,
                            "success": True,
                        }
                    )
                    + "\n"
                )
    print(
        f"Wrote {written} new Video/VLM stage annotations to {args.output}; "
        f"skipped {len(completed)} completed trajectories; failed {failed}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
