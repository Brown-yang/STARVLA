"""Compare two recorded, matched evaluations and extract real video frames."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys


def load_episodes(directory):
    stream = directory / "episode_results.jsonl"
    if stream.is_file():
        rows = [json.loads(line) for line in stream.read_text().splitlines() if line.strip()]
    else:
        rows = []
        for path in sorted(directory.glob("*.json")):
            item = json.loads(path.read_text())
            if isinstance(item, dict) and item.get("event") == "episode_result":
                rows.append(item)
    records = {}
    for row in rows:
        if row.get("event") != "episode_result":
            continue
        key = (row["benchmark"], row.get("task_suite", ""), row["task"], row["seed"], row["episode_index"])
        if key in records or not row.get("initial_state_sha256") or type(row["success"]) is not bool:
            raise ValueError(f"Duplicate, missing reset fingerprint, or invalid outcome: {key}")
        records[key] = row
    if not records:
        raise ValueError(f"No episode records in {directory}")
    if len({record["checkpoint"] for record in records.values()}) != 1:
        raise ValueError(f"Multiple checkpoints in {directory}")
    return records


def paired_rows(fixed, endpoint):
    if fixed.keys() != endpoint.keys():
        raise ValueError(f"Reset sets differ: fixed-only={len(fixed.keys()-endpoint.keys())}, "
                         f"endpoint-only={len(endpoint.keys()-fixed.keys())}")
    groups = defaultdict(list)
    for key, a in sorted(fixed.items()):
        b = endpoint[key]
        for field in ("initial_state_sha256", "variation", "instruction"):
            if a.get(field) != b.get(field):
                raise ValueError(f"Different {field} for {key}")
        groups[key[:3]].append((a["success"], b["success"]))
    for (benchmark, suite, task), outcomes in groups.items():
        n = len(outcomes)
        wins = sum(b and not a for a, b in outcomes)
        losses = sum(a and not b for a, b in outcomes)
        yield dict(benchmark=benchmark, suite=suite, task=task, pairs=n,
                   fixed_successes=sum(a for a, _ in outcomes),
                   endpoint_successes=sum(b for _, b in outcomes),
                   endpoint_only=wins, fixed_only=losses, delta_pp=round(100*(wins-losses)/n, 3))


def filmstrip(directories, rows, frames, output):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    last = min(row["steps"] for row in rows)
    if frames is None:
        frames = sorted({round(last*i/3) for i in range(4)})
    if not frames or min(frames) < 0 or max(frames) > last or frames != sorted(set(frames)):
        raise ValueError(f"Specify increasing frame indices in the shared range 0..{last}")
    tiles = []
    for label, directory, row in zip(("Fixed-H", "Stage endpoint"), directories, rows):
        if not row["video"]:
            raise ValueError(f"No recorded video for {row['task']}, reset {row['episode_index']}")
        reader = imageio.get_reader(directory / row["video"])
        try:
            tiles.append((label, [Image.fromarray(reader.get_data(t)).convert("RGB") for t in frames]))
        finally:
            reader.close()
    w, h = tiles[0][1][0].size
    if any(tile.size != (w, h) for _, images in tiles for tile in images):
        raise ValueError("Paired videos use different camera resolutions")
    gap, header = 4, 24
    canvas = Image.new("RGB", ((w+gap)*len(frames)-gap, (h+header+gap)*2-gap), "white")
    draw = ImageDraw.Draw(canvas)
    for r, (label, images) in enumerate(tiles):
        y = r*(h+header+gap)
        for c, (step, tile) in enumerate(zip(frames, images)):
            x = c*(w+gap)
            draw.text((x+2, y+4), f"{label}  t={step}", fill="#203548")
            canvas.paste(tile, (x, y+header))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixed", type=Path, required=True)
    p.add_argument("--endpoint", type=Path, required=True)
    p.add_argument("--figure", type=Path, help="Optional PNG for a single task and reset")
    p.add_argument("--task", help="Exact task string or LIBERO numeric task ID")
    p.add_argument("--episode", type=int)
    p.add_argument("--frames", type=int, nargs="+", help="Common action steps; frame 0 precedes the first action")
    args = p.parse_args()
    fixed, endpoint = (load_episodes(d) for d in (args.fixed, args.endpoint))
    results = list(paired_rows(fixed, endpoint))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)
    if args.figure:
        keys = [k for k, r in fixed.items() if args.episode == r["episode_index"] and
                (args.task == r["task"] or ("task_id" in r and args.task == str(r["task_id"])))]
        if len(keys) != 1:
            p.error("Specify a unique --task and --episode for --figure")
        k = keys[0]
        filmstrip((args.fixed, args.endpoint), (fixed[k], endpoint[k]), args.frames, args.figure)


if __name__ == "__main__":
    main()
