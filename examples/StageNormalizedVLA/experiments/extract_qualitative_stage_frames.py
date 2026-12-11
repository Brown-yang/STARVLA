"""Extract predicted-stage frames from the small Figure 7 rollout set.

Only stages actually emitted by the online tracker are labeled.  Missing
stages are recorded in the manifest and are never filled by temporal
interpolation, which would turn an unlabeled frame into fabricated evidence.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import imageio.v2 as imageio


STAGE_NAMES = {
    0: "approach",
    1: "contact",
    2: "grasp",
    3: "manipulate",
    4: "transfer",
    5: "release",
}


def _video_for_episode(root: Path, task: str, episode: int) -> Path:
    prefix = f"rollout_{task.replace(' ', '_')}_episode{episode}_"
    matches = sorted(root.glob(prefix + "*.mp4"))
    if len(matches) != 1:
        raise ValueError(f"expected one video matching {prefix}*.mp4, found {matches}")
    return matches[0]


def extract(rollout_path: Path, video_dir: Path, output_dir: Path) -> list[dict]:
    predictions = defaultdict(list)
    for line in rollout_path.read_text(errors="ignore").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("event") == "stage_prediction":
            key = (int(row["task_id"]), int(row["episode_index"]), str(row["task"]))
            predictions[key].append(row)
    if not predictions:
        raise ValueError(f"no stage predictions in {rollout_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for (task_id, episode, task), rows in sorted(predictions.items()):
        video = _video_for_episode(video_dir, task, episode)
        first_by_stage = {}
        for row in sorted(rows, key=lambda item: int(item["step_index"])):
            stage_id = int(row["predicted_stage_id"])
            if stage_id in STAGE_NAMES:
                first_by_stage.setdefault(stage_id, int(row["step_index"]))
        reader = imageio.get_reader(video)
        try:
            for stage_id, step_index in sorted(first_by_stage.items()):
                frame = reader.get_data(step_index)
                frame_path = output_dir / (
                    f"task_{task_id}_episode_{episode}_stage_{stage_id}_{STAGE_NAMES[stage_id]}.png"
                )
                imageio.imwrite(frame_path, frame)
                manifest.append(
                    {
                        "task_id": task_id,
                        "task": task,
                        "episode_index": episode,
                        "stage_id": stage_id,
                        "stage_name": STAGE_NAMES[stage_id],
                        "step_index": step_index,
                        "frame_path": str(frame_path),
                        "video_path": str(video),
                    }
                )
        finally:
            reader.close()
        present = sorted(first_by_stage)
        manifest.append(
            {
                "task_id": task_id,
                "task": task,
                "episode_index": episode,
                "event": "stage_coverage",
                "present_stage_ids": present,
                "missing_stage_ids": sorted(set(STAGE_NAMES).difference(present)),
                "video_path": str(video),
            }
        )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout", required=True)
    parser.add_argument("--video-dir", required=True)
    parser.add_argument("--output-dir", default="paper/results/qualitative_stage_frames")
    parser.add_argument(
        "--manifest", default="paper/results/qualitative_stage_frames_manifest.jsonl"
    )
    args = parser.parse_args(argv)
    rows = extract(Path(args.rollout), Path(args.video_dir), Path(args.output_dir))
    manifest = Path(args.manifest)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(f"Wrote {len(rows)} audited qualitative rows to {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
