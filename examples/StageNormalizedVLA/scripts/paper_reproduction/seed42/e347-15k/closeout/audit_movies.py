import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av

D = Path(__file__).resolve().parent


def check(item):
    p, n = item
    count = 0
    last = -1
    err = ""
    try:
        with av.open(str(D / p)) as c:
            stream = c.streams.video[0]
            stream.thread_count = 1
            for frame in c.decode(video=0):
                if frame.width <= 0 or frame.height <= 0 or frame.is_corrupt:
                    raise ValueError("corrupt frame")
                if frame.pts is None or frame.pts <= last:
                    raise ValueError("timestamp")
                last = frame.pts
                count += 1
        if count != n:
            err = f"frames {count}, expected {n}"
    except Exception as e:
        err = str(e) or type(e).__name__
    return [p, n, count, err]


def collect(meta):
    out = Path(json.loads(meta.read_text())["output"])
    if (out / "episode_results.jsonl").exists():
        data = map(json.loads, (out / "episode_results.jsonl").open())
    else:
        data = (json.loads(f.read_text()) for f in sorted(out.glob("*_????.json")))
    jobs = [(os.path.relpath(out / r["video"], D), r["steps"] + 1) for r in data]
    assert len(jobs) == (40 if "rlbench" in meta.name else 400)
    return jobs


def audit(title, jobs):
    path = D / (title + "-video-audit.csv")
    tmp = path.with_suffix(".tmp")
    bad = 0
    frames = 0
    with tmp.open("w") as f, ThreadPoolExecutor(max_workers=2) as pool:
        w = csv.writer(f)
        w.writerow(["video", "expected", "decoded", "issue"])
        for i, row in enumerate(pool.map(check, jobs), 1):
            frames += row[2]
            bad += bool(row[3])
            w.writerow(row)
            if i % 200 == 0:
                print(title, i, "/", len(jobs), bad, "issues", flush=True)
    tmp.replace(path)
    print(title, "complete", len(jobs), "videos", frames, "frames", bad, "issues", flush=True)
    path.with_suffix(".json").write_text(json.dumps(dict(videos=len(jobs), frames=frames, issues=bad)) + "\n")


R = D.parents[1]
if sys.argv[1] == "main":
    files = [p for sub in ("fixed-h8-15k", "endpoint-full-15k") for p in sorted((R / sub).glob("*-test.json"))]
    jobs = [job for f in files for job in collect(f)]
    names = {
        r[m + "_video"] for r in csv.DictReader((D / "all_resets.csv").open()) for m in ("fixed_h8", "endpoint", "full")
    }
    assert len(jobs) == len(names) == 4920 and names == set(x[0] for x in jobs)
    audit("main", jobs)
else:
    e4 = D.parent / "e4"
    while True:
        files = sorted(e4.glob("*.result.json"))
        for p in files:
            title = p.name.split(".")[0]
            if not (D / (title + "-video-audit.json")).exists():
                audit(title, collect(p))
        if len(files) == 10 or "finished failure_flag=" in (e4 / "queue.log").read_text().splitlines()[-1]:
            break
        time.sleep(120)
