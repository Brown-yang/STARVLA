"""Install and validate modality metadata for the selected RLBench v3 datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DATASET_NAMES = (
    "rlbench_pick_and_lift",
    "rlbench_plug_charger_in_power_supply",
    "rlbench_stack_blocks",
)


def modality_metadata() -> dict:
    return {
        "state": {
            "position": {"start": 0, "end": 3, "original_key": "observation.state.ee"},
            "rotation": {
                "start": 3,
                "end": 7,
                "rotation_type": "quaternion",
                "original_key": "observation.state.ee",
            },
            "gripper": {"start": 7, "end": 8, "original_key": "observation.state.ee"},
        },
        "action": {
            "position": {"start": 0, "end": 3, "original_key": "action.ee"},
            "rotation": {
                "start": 3,
                "end": 7,
                "rotation_type": "quaternion",
                "original_key": "action.ee",
            },
            "gripper": {"start": 7, "end": 8, "original_key": "action.ee"},
        },
        "video": {
            "front": {"original_key": "observation.images.front"},
            "wrist": {"original_key": "observation.images.wrist"},
        },
        "annotation": {
            "human.action.task_description": {"original_key": "task_index"},
        },
    }


def prepare_dataset(dataset_path: str | Path) -> dict:
    dataset_path = Path(dataset_path)
    info_path = dataset_path / "meta" / "info.json"
    episodes_dir = dataset_path / "meta" / "episodes"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing RLBench info.json: {info_path}")
    info = json.loads(info_path.read_text())
    if info.get("codebase_version") != "v3.0":
        raise ValueError(f"Expected LeRobot v3.0, got {info.get('codebase_version')!r}")
    required = {
        "action.ee": 8,
        "observation.state.ee": 8,
        "observation.images.front": None,
        "observation.images.wrist": None,
    }
    features = info.get("features", {})
    missing = [key for key in required if key not in features]
    if missing:
        raise ValueError(f"Missing required RLBench features: {missing}")
    for key, expected_dim in required.items():
        if expected_dim is not None and int(features[key]["shape"][0]) != expected_dim:
            raise ValueError(f"Expected {key} dimension {expected_dim}, got {features[key]['shape']}")
    episode_files = sorted(episodes_dir.glob("*/*.parquet"))
    if not episode_files:
        raise FileNotFoundError(f"Missing LeRobot v3 episode metadata under {episodes_dir}")

    modality_path = dataset_path / "meta" / "modality.json"
    modality_path.write_text(json.dumps(modality_metadata(), indent=2) + "\n")
    return {
        "dataset": dataset_path.name,
        "episodes": int(info["total_episodes"]),
        "frames": int(info["total_frames"]),
        "modality_path": str(modality_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--dataset", action="append", default=[])
    args = parser.parse_args(argv)
    names = args.dataset or list(DATASET_NAMES)
    summaries = [prepare_dataset(Path(args.data_root) / name) for name in names]
    print(json.dumps({"datasets": summaries}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
