"""Training-demonstration diagnostics only, never an independent test."""

import json
import os
from pathlib import Path

import av
import numpy as np
import torch
from latent import P, encode, wm

suite = os.environ["LATENT_RUN"].split("_endpoint")[0]
D = Path(__file__).resolve().parent
dataset = P / "Datasets/LEROBOT_LIBERO_DATA" / f"{suite}_no_noops_1.0.0_lerobot"


def read(n):
    return list(map(json.loads, (dataset / "meta" / n).open()))


episodes = read("episodes.jsonl")
annotations = read("stage_annotations.jsonl")


def video(ep, view, times):
    p = dataset / f"videos/chunk-000/observation.images.{view}/episode_{ep:06d}.mp4"
    frames = {}
    with av.open(str(p)) as c:
        c.streams.video[0].thread_count = 1
        for i, f in enumerate(c.decode(video=0)):
            if i in times:
                frames[i] = f.to_ndarray(format="rgb24")
            if i == max(times):
                break
    if set(frames) != set(times):
        raise ValueError((p, times))
    return frames


@torch.inference_mode()
def probe(ep, task, a):
    start, end = a["start"], a["end"]
    points = [start + round((end - start) * frac) for frac in (0.2, 0.5, 0.8)]
    times = sorted({t + i for t in points for i in [-4, -2, 0]} | {end})
    views = [video(ep, v, times) for v in ["image", "wrist_image"]]
    frames = [np.stack([v[t] for v in views]) for t in times]
    z = torch.cat([encode(frames[i : i + 3], task) for i in range(0, len(frames), 3)])
    vec = dict(zip(times, z))
    hist = torch.stack([torch.stack([vec[t - 4], vec[t - 2], vec[t]]) for t in points])
    cur = hist[:, -1]
    pred = wm(current_latent=cur, stage_history_latents=hist)
    copy_error = (cur - vec[end]).square().mean(-1)
    model_error = (pred.predicted_goal - vec[end]).square().mean(-1)
    assert torch.isfinite(model_error).all()
    return [
        dict(
            split="training_demo_diagnostic",
            suite=suite,
            episode=ep,
            task=task,
            stage=a["stage"],
            progress=(t - start) / (end - start),
            frame=t,
            annotation=a["stage_id"],
            tracker=int(pred.stage_ids[i]),
            copy_mse=float(copy_error[i]),
            endpoint_mse=float(model_error[i]),
        )
        for i, t in enumerate(points)
    ]


tasks = set()
for ep in episodes:
    task = ep["tasks"][0]
    idx = ep["episode_index"]
    if task in tasks:
        continue
    segments = [
        a
        for a in annotations
        if a["trajectory_id"] == idx and a["start"] >= 4 and a["end"] - a["start"] >= 10 and a["end"] < ep["length"]
    ]
    if not segments:
        continue
    tasks.add(task)
    a = max(segments, key=lambda x: x["end"] - x["start"])
    out = D / f"{suite}-demo-{idx:04d}.json"
    if out.exists():
        continue
    rows = probe(idx, task, a)
    out.with_suffix(".tmp").write_text(json.dumps(rows, allow_nan=False) + "\n")
    out.with_suffix(".tmp").replace(out)
    print(suite, len(tasks), idx, task, flush=True)
assert len(tasks) == 10
