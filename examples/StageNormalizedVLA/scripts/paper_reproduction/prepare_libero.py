"""Prepare only the requested IPEC LIBERO suites. Network access is opt-in."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
SUITES = ("libero_spatial", "libero_object")


def prepare(root, suite, download=False):
    name = f"{suite}_no_noops_1.0.0_lerobot"
    dataset = root / name
    if download:
        subprocess.run(["hf", "download", f"IPEC-COMMUNITY/{name}", "--repo-type",
                        "dataset", "--local-dir", str(dataset)], check=True)

    def check(path):
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing or empty {path}. Restore the dataset or use --download.")
        if path.stat().st_size < 1024 and path.read_bytes().startswith(b"version https://git-lfs"):
            raise ValueError(f"Unresolved LFS pointer: {path}")
        return path

    meta = dataset / "meta"
    info = json.loads(check(meta / "info.json").read_text())
    if info["total_tasks"] != 10 or info["total_episodes"] <= 0:
        raise ValueError(f"Unexpected dataset metadata: {dataset}")
    episodes = [json.loads(line) for line in check(meta / "episodes.jsonl").read_text().splitlines() if line.strip()]
    if (sorted(e["episode_index"] for e in episodes) != list(range(info["total_episodes"]))
            or sum(e["length"] for e in episodes) != info["total_frames"]):
        raise ValueError(f"Incomplete episode metadata: {dataset}")
    for e in episodes:
        i = e["episode_index"]
        fields = dict(episode_index=i, episode_chunk=i // info["chunks_size"])
        check(dataset / info["data_path"].format(**fields))
        for key in ("observation.images.image", "observation.images.wrist_image"):
            check(dataset / info["video_path"].format(video_key=key, **fields))
    modality = meta / "modality.json"
    if not modality.exists():
        shutil.copyfile(REPO / "examples/LIBERO/train_files/modality.json", modality)
    json.loads(check(modality).read_text())
    print(f"{suite}: verified {len(episodes)} episodes, two cameras, {info['total_frames']} frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch via the hf CLI before checking")
    parser.add_argument("--data-root", type=Path, default=REPO / "playground/Datasets/LEROBOT_LIBERO_DATA")
    parser.add_argument("--suite", action="append", choices=SUITES)
    args = parser.parse_args()
    for suite in args.suite or SUITES:
        prepare(args.data_root, suite, args.download)
