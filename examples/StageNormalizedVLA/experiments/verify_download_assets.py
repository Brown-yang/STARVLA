"""Verify the pinned local assets used by the final-paper reproduction."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


EXPECTED_FILES = {
    "playground/Pretrained_models/Qwen2.5-VL-3B-Instruct/model-00001-of-00002.safetensors": 3_982_649_232,
    "playground/Pretrained_models/Qwen2.5-VL-3B-Instruct/model-00002-of-00002.safetensors": 3_526_688_744,
    "playground/Pretrained_models/Qwen3-VL-4B-Instruct/model-00001-of-00002.safetensors": 4_967_229_296,
    "playground/Pretrained_models/Qwen3-VL-4B-Instruct/model-00002-of-00002.safetensors": 3_908_490_048,
    "playground/Pretrained_models/Qwen2.5-VL-GR00T-LIBERO-4in1/checkpoints/steps_30000_pytorch_model.pt": 8_442_334_155,
    "playground/Downloads/LIBERO-8f1084e.tar.gz": 243_454_641,
}

REQUIRED_FILES = (
    "playground/Pretrained_models/Qwen2.5-VL-3B-Instruct/config.json",
    "playground/Pretrained_models/Qwen2.5-VL-3B-Instruct/model.safetensors.index.json",
    "playground/Pretrained_models/Qwen3-VL-4B-Instruct/config.json",
    "playground/Pretrained_models/Qwen3-VL-4B-Instruct/model.safetensors.index.json",
    "playground/Pretrained_models/Qwen2.5-VL-GR00T-LIBERO-4in1/config.json",
    "playground/Pretrained_models/Qwen2.5-VL-GR00T-LIBERO-4in1/dataset_statistics.json",
    "playground/Datasets/LEROBOT_LIBERO_DATA/libero_goal_no_noops_1.0.0_lerobot/meta/info.json",
    "playground/ThirdParty/LIBERO/libero/libero/benchmark/__init__.py",
)

EXPECTED_SHA256 = {
    "playground/Pretrained_models/Qwen2.5-VL-GR00T-LIBERO-4in1/checkpoints/steps_30000_pytorch_model.pt":
        "26b36799a702ca920467c987096a8ccb5f476c6965af6c7f2fd419ecb6893bf2",
    "playground/Downloads/LIBERO-8f1084e.tar.gz":
        "05ffcf8349b2e7ef31b038451253d76ca757debbf88c3a0c1de569ca38a80b14",
}

DATASET_REPO = "playground/Datasets/LEROBOT_LIBERO_DATA/libero_goal_no_noops_1.0.0_lerobot"
DATASET_COMMIT = "222cf888ed360fad0a5f983748c1cc40743d43e7"
OFFICIAL_GOAL_REPORT = "paper/results/runtime_gates/official_libero_goal_hdf5.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify(root: Path, *, hashes: bool = True) -> dict:
    checked = []
    for relative, expected_size in EXPECTED_FILES.items():
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            raise ValueError(f"Size mismatch for {path}: {actual_size} != {expected_size}")
        checked.append(relative)
    for relative in REQUIRED_FILES:
        if not (root / relative).is_file():
            raise FileNotFoundError(root / relative)
        checked.append(relative)

    commit = subprocess.run(
        ["git", "-C", str(root / DATASET_REPO), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if commit != DATASET_COMMIT:
        raise ValueError(f"Dataset commit mismatch: {commit} != {DATASET_COMMIT}")

    official_report_path = root / OFFICIAL_GOAL_REPORT
    if not official_report_path.is_file():
        raise FileNotFoundError(official_report_path)
    official = json.loads(official_report_path.read_text())
    if (
        official.get("status") != "passed"
        or int(official.get("total_files", -1)) != 10
        or int(official.get("total_demonstrations", -1)) != 500
        or int(official.get("total_bytes", -1)) != 6_373_112_875
    ):
        raise ValueError(f"Invalid official LIBERO-Goal report: {official_report_path}")
    if len(official.get("files", [])) != 10:
        raise ValueError("Official LIBERO-Goal report does not contain ten file records")
    for row in official["files"]:
        path = root / row["file"]
        if not path.is_file() or path.stat().st_size != int(row["bytes"]):
            raise ValueError(f"Official LIBERO-Goal file mismatch: {path}")
        if int(row.get("demonstrations", -1)) != 50:
            raise ValueError(f"Official LIBERO-Goal demonstration mismatch: {path}")
        checked.append(str(path.relative_to(root)))

    digests = {}
    if hashes:
        for relative, expected in EXPECTED_SHA256.items():
            actual = sha256(root / relative)
            if actual != expected:
                raise ValueError(f"SHA-256 mismatch for {relative}: {actual} != {expected}")
            digests[relative] = actual
        for row in official["files"]:
            relative = row["file"]
            actual = sha256(root / relative)
            if actual != row["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {relative}: {actual} != {row['sha256']}")
            digests[relative] = actual
    return {
        "status": "passed",
        "files_checked": len(checked),
        "dataset_commit": commit,
        "official_libero_goal_files": official["total_files"],
        "official_libero_goal_demonstrations": official["total_demonstrations"],
        "official_libero_goal_bytes": official["total_bytes"],
        "sha256": digests,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--skip-hashes", action="store_true", help="Only run the fast size/path/commit checks")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.root.resolve(), hashes=not args.skip_hashes)
    payload = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
