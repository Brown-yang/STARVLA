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


# Keep current and target frames fixed. Change the history clock only.
histories = {"half": (-2, -1, 0), "normal": (-4, -2, 0), "double": (-8, -4, 0), "held": (0, 0, 0)}


@torch.inference_mode()
def run(p):
    old = json.loads(p.read_text())
    idx = old[0]["episode"]
    task = old[0]["task"]
    seg = [s for s in annotations if s["trajectory_id"] == idx and s["start"] <= old[0]["frame"] <= s["end"]]
    if len(seg) != 1:
        raise ValueError(p)
    end = seg[0]["end"]
    times = sorted({max(0, r["frame"] + j) for r in old for offsets in histories.values() for j in offsets} | {end})
    views = [video(idx, v, times) for v in ["image", "wrist_image"]]
    frames = [np.stack([v[t] for v in views]) for t in times]
    z = torch.cat([encode(frames[i : i + 3], task) for i in range(0, len(frames), 3)])
    vectors = dict(zip(times, z))
    request = [
        (r, name, tuple(max(0, r["frame"] + j) for j in offsets)) for r in old for name, offsets in histories.items()
    ]
    h = torch.stack([torch.stack([vectors[t] for t in ts]) for _, _, ts in request])
    out = wm(current_latent=h[:, -1], stage_history_latents=h)
    errors = (out.predicted_goal - vectors[end]).square().mean(-1)
    assert torch.isfinite(errors).all()
    return [
        dict(
            suite=suite,
            task=task,
            episode=idx,
            phase=r["progress"],
            t=r["frame"],
            target=end,
            history=ts,
            condition=name,
            offline_stage=r["annotation"],
            tracker=int(out.stage_ids[i]),
            endpoint_mse=float(errors[i]),
            copy_mse=float((h[i, -1] - vectors[end]).square().mean()),
        )
        for i, (r, name, ts) in enumerate(request)
    ]


paths = sorted(D.glob(f"{suite}-demo-*.json"))
assert len(paths) == 10
for p in paths:
    dest = D / "speed" / p.name
    if dest.exists():
        continue
    result = run(p)
    dest.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False) + "\n")
    dest.with_suffix(".tmp").replace(dest)
    print(p.name, len(result), flush=True)
