"""Create a local, balanced preview ZIP from a published episode and video index."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile


def read_rows(file):
    with file.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("video_root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    root = args.video_root.resolve()
    index = {r["id"]: r for r in read_rows(args.report / "videos.csv")}
    pairs = read_rows(args.report / "paired_episodes.csv")
    # Fixed order within each outcome. No manual selection by visual appeal.
    samples = {}
    for row in sorted(pairs, key=lambda r: tuple(int(r[k]) for k in ("train_seed","task_id","reset"))):
        key = (row["suite"], row["fixed_success"], row["endpoint_success"])
        samples.setdefault(key, row)
    if len(samples) != 8:
        raise ValueError("Expected four outcome classes for each LIBERO suite")
    manifest = io.StringIO()
    writer = csv.DictWriter(manifest, fieldnames=list(pairs[0]), lineterminator="\n")
    writer.writeheader()
    with ZipFile(args.output, "x") as archive:
        for key, row in sorted(samples.items()):
            writer.writerow(row)
            print(*key, row["train_seed"], row["task_id"], row["reset"])
            for method in ("fixed", "endpoint"):
                video_id = row[method + "_video"]
                record = index[video_id]
                path = (root / record["path"]).resolve()
                if not path.is_relative_to(root) or record["status"] != "test":
                    raise ValueError(f"Invalid test video {video_id}")
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != record["sha256"]:
                    raise ValueError(f"Checksum mismatch for {video_id}")
                archive.writestr(f"{video_id}.mp4", data)
        archive.writestr("samples.csv", manifest.getvalue())


if __name__ == "__main__":
    main()
