import collections
import csv
import json
import random
from pathlib import Path

import av

D = Path(__file__).resolve().parent
P = D.parents[2]


def write(name, rows):
    with (D / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


rng = random.Random(42)
records = []
sample = []
stats = []
for suite in ["libero_goal", "libero_10"]:
    root = P / "evaluations/paper-15k-1b7e827" / f"{suite}_endpoint_s42/test"
    seen = set()
    for line in (root / "episode_results.jsonl").open():
        r = json.loads(line)
        n = r["steps"]
        seq = r["stage_predictions"]
        k = (r["task_id"], r["episode_index"])
        assert k not in seen and r["seed"] == 7 and r["task_suite"] == suite
        seen.add(k)
        ids = [x["predicted_stage_id"] for x in seq]
        t = [x["step_index"] for x in seq]
        assert t == list(range(0, n, 8)), (k, n, t)
        changes = sum(a != b for a, b in zip(ids, ids[1:]))
        records.append(
            dict(
                suite=suite,
                task_id=k[0],
                episode=k[1],
                task=r["task"],
                success=int(r["success"]),
                steps=n,
                tracker_calls=len(ids),
                switches=changes,
                video=str(root / r["video"]),
                reset=r["initial_state_sha256"],
            )
        )
    assert len(seen) == 400
    for y in [0, 1]:
        group = [r for r in records if r["suite"] == suite and r["success"] == y]
        stats.append(
            dict(
                suite=suite,
                success=y,
                episodes=len(group),
                steps=sum(r["steps"] for r in group),
                tracker_calls=sum(r["tracker_calls"] for r in group),
                switches_per_100_steps=round(
                    100 * sum(r["switches"] for r in group) / sum(r["steps"] for r in group), 3
                ),
            )
        )
        rng.shuffle(group)
        tasks = collections.defaultdict(list)
        for r in group:
            tasks[r["task_id"]].append(r)
        chosen = []
        while len(chosen) < 20:
            for g in tasks.values():
                if g and len(chosen) < 20:
                    chosen.append(g.pop())
        sample.extend(chosen)
write("rollouts.csv", records)
write("diagnostics.csv", stats)
rng.shuffle(sample)
(D / "clips").mkdir(exist_ok=True)
blind = []
key = []
for i, r in enumerate(sample):
    name = f"clip{i:03d}"
    p = Path(r["video"])
    with av.open(str(p)) as v:
        frames = v.streams.video[0].frames
        assert frames == r["steps"] + 1, (name, frames, r["steps"])
        assert next(v.decode(video=0)).width > 0
    clip = D / "clips" / f"{name}.mp4"
    if not clip.exists():
        clip.symlink_to(p)
    key.append(dict(clip=name, **r))
    blind.append(dict(clip=name, task=r["task"], first_frame=0, last_action_frame=r["steps"] - 1))
write("sample_key.csv", key)
write("blind_index.csv", blind)
with (D / "labels_template.csv").open("w") as f:
    f.write("clip,start_frame,end_frame,stage_id,annotator\n")
print(
    "validated",
    len(records),
    "episodes",
    sum(r["tracker_calls"] for r in records),
    "predictions",
    len(key),
    "sampled clips",
)
