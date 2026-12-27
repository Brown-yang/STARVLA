"""Check the published seed-42 tables and optionally a local Hugging Face snapshot."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

METHODS = ("fixed_h8", "endpoint", "full")
SUITES = ("libero_goal", "libero_10", "libero_object", "libero_spatial", "rlbench_contact_rich")
ABLATIONS = ("neither", "reward_only", "prox_only", "uniform", "coarse")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(test, detail):
    if not test:
        raise ValueError(detail)


def verify(root, movies=None):
    videos = {}
    for row in read_csv(root / "videos.csv"):
        name = row["path"]
        require(
            name not in videos
            and name.endswith(".mp4")
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts,
            name,
        )
        require(int(row["bytes"]) > 0 and re.fullmatch("[0-9a-f]{64}", row["sha256"]), name)
        if movies is not None:
            path = movies / name
            require(path.stat().st_size == int(row["bytes"]), name)
            require(hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"], name)
        videos[name] = row
    main = read_csv(root / "main.csv")
    e4 = read_csv(root / "e4.csv")
    groups = {(r["suite"], r["variant"]): r for r in main + e4}
    expected = {(s, m) for s in SUITES for m in METHODS} | {(s, v) for s in SUITES[:2] for v in ABLATIONS}
    require(len(groups) == len(main) + len(e4) and groups.keys() == expected, "unexpected group manifest")
    episodes = defaultdict(dict)
    used = set()
    for r in read_csv(root / "episodes.csv"):
        group = r["suite"], r["variant"]
        key = r["task"], int(r["reset"])
        path = r["video"]
        require(group in groups and key not in episodes[group], (group, key))
        require(path in videos and path not in used and videos[path]["status"] == "test", path)
        require(r["success"] in ("0", "1") and int(r["frames"]) > 0 and r["fingerprint"], path)
        used.add(path)
        episodes[group][key] = r
    verified = 0
    for (suite, method), r in groups.items():
        g = suite, method
        rows = episodes[g]
        if r["status"] == "pending":
            require(method in ABLATIONS and not rows and not any(r[k] for k in ("n", "successes", "success_pct")), g)
            continue
        n = 40 if suite == "rlbench_contact_rich" else 400
        require(r["status"] == "verified" and len(rows) == int(r["n"]) == n, g)
        wins = sum(int(x["success"]) for x in rows.values())
        require(wins == int(r["successes"]) and abs(100 * wins / n - float(r["success_pct"])) < 1e-6, g)
        ref = episodes[suite, "fixed_h8"]
        require(rows.keys() == ref.keys() and all(y["fingerprint"] == ref[k]["fingerprint"] for k, y in rows.items()), g)
        verified += 1
    paired = read_csv(root / "e4_paired.csv")
    require(
        {(r["suite"], r["variant"]) for r in paired}
        == {(r["suite"], r["variant"]) for r in e4 if r["status"] == "verified"}
        and len(paired) == verified - 15,
        "E4 coverage",
    )
    for r in paired:
        s, v = r["suite"], r["variant"]
        ref = "endpoint" if v in ("uniform", "coarse") else "full"
        require(r["reference"] == ref, (s, v))
        delta = Counter(int(x["success"]) - int(episodes[s, ref][k]["success"]) for k, x in episodes[s, v].items())
        require(
            int(r["pairs"]) == 400
            and int(r["variant_only"]) == delta[1]
            and int(r["reference_only"]) == delta[-1]
            and float(r["delta_pp"]) == (delta[1] - delta[-1]) / 4,
            (s, v),
        )
    resets = read_csv(root / "all_resets.csv")
    require(len(resets) == len({(x["suite"], x["task"], x["reset"]) for x in resets}) == 1640, "reset coverage")
    for r in resets + read_csv(root / "video_selection.csv"):
        for m in METHODS:
            x = episodes[r["suite"], m][r["task"], int(r["reset"])]
            require(
                r[m + "_video"] == x["video"] and r[m] == x["success"] and r["fingerprint"] == x["fingerprint"],
                x["video"],
            )
    e3 = list(map(json.loads, (root / "e3_records.jsonl").read_text().splitlines()))
    e7 = list(map(json.loads, (root / "e7_records.jsonl").read_text().splitlines()))
    require(
        len(e3) == 240
        and len(e7) == 364
        and all(len(r["success"]) == len(r["pred"]) == len(r["measured"]) == 8 for r in e7),
        "probe coverage",
    )
    print(f"{verified} verified groups, {len(used)} test episodes, {len(videos)} indexed MP4s")
    if movies is not None:
        print("MP4 sizes and SHA-256 hashes match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--movies", type=Path, help="Dataset root with MP4s downloaded at the documented revision")
    args = parser.parse_args()
    verify(args.results, args.movies)
