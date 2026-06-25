"""Build the Video/VLM annotation manifest from a LeRobot v2 dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_manifest_records(
    dataset_root: str | Path,
    *,
    video_key: str = "observation.images.image",
    start_episode: int = 0,
    limit: int | None = None,
) -> list[dict]:
    root = Path(dataset_root).resolve()
    info_path = root / "meta" / "info.json"
    episodes_path = root / "meta" / "episodes.jsonl"
    if not info_path.is_file():
        raise FileNotFoundError(f"Expected LeRobot metadata under {root / 'meta'}")

    info = json.loads(info_path.read_text())
    features = info.get("features", {})
    if video_key not in features or features[video_key].get("dtype") not in {"video", "image"}:
        raise ValueError(f"Unknown image/video feature {video_key!r}; available: {sorted(features)}")

    if info.get("codebase_version") == "v3.0":
        import pandas as pd

        episode_files = sorted((root / "meta" / "episodes").glob("*/*.parquet"))
        if not episode_files:
            raise FileNotFoundError(f"Expected LeRobot v3 episode metadata under {root / 'meta' / 'episodes'}")
        episodes = pd.concat([pd.read_parquet(path) for path in episode_files], ignore_index=True)
        file_bases = (
            episodes.groupby(["data/chunk_index", "data/file_index"])["dataset_from_index"]
            .min()
            .to_dict()
        )
        records = []
        for episode in episodes.to_dict(orient="records"):
            episode_index = int(episode["episode_index"])
            if episode_index < start_episode:
                continue
            tasks = episode.get("tasks")
            instruction = str(list(tasks)[0]) if tasks is not None and len(tasks) else ""
            chunk_index = int(episode["data/chunk_index"])
            file_index = int(episode["data/file_index"])
            file_base = int(file_bases[(chunk_index, file_index)])
            parquet_path = root / str(info["data_path"]).format(
                chunk_index=chunk_index,
                file_index=file_index,
            )
            if not parquet_path.is_file():
                raise FileNotFoundError(f"Missing episode parquet: {parquet_path}")
            records.append(
                {
                    "trajectory_id": episode_index,
                    "parquet_path": str(parquet_path),
                    "image_key": video_key,
                    "row_start": int(episode["dataset_from_index"]) - file_base,
                    "row_end": int(episode["dataset_to_index"]) - file_base,
                    "instruction": instruction,
                    "num_steps": int(episode["length"]),
                }
            )
            if limit is not None and len(records) >= limit:
                break
        return records

    if not episodes_path.is_file():
        raise FileNotFoundError(f"Expected LeRobot v2 episode metadata: {episodes_path}")

    chunk_size = int(info.get("chunks_size", 1000))
    video_template = str(
        info.get(
            "video_path",
            "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        )
    )
    records = []
    for line in episodes_path.read_text().splitlines():
        if not line.strip():
            continue
        episode = json.loads(line)
        episode_index = int(episode["episode_index"])
        if episode_index < start_episode:
            continue
        tasks = episode.get("tasks") or []
        instruction = str(tasks[0]) if tasks else str(episode.get("task", ""))
        relative_video = video_template.format(
            episode_chunk=episode_index // chunk_size,
            episode_index=episode_index,
            video_key=video_key,
        )
        video_path = root / relative_video
        if not video_path.is_file():
            raise FileNotFoundError(f"Missing episode video: {video_path}")
        records.append(
            {
                "trajectory_id": episode_index,
                "video_path": str(video_path),
                "instruction": instruction,
                "num_steps": int(episode["length"]),
            }
        )
        if limit is not None and len(records) >= limit:
            break
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--video-key", default="observation.images.image")
    parser.add_argument("--start-episode", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    records = build_manifest_records(
        args.dataset_root,
        video_key=args.video_key,
        start_episode=args.start_episode,
        limit=args.limit,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(record) + "\n" for record in records))
    print(json.dumps({"output": str(output), "num_trajectories": len(records)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
