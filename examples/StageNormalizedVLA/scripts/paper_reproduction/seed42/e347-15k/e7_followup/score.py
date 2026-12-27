import json
import time
from pathlib import Path

import numpy as np
import torch
from latent import encode, stats, wm


def quality(x, y):
    pos = x[y]
    neg = x[~y]
    pairs = pos[:, None] - neg
    return dict(
        pair_accuracy=float(((pairs > 0) + 0.5 * (pairs == 0)).mean()) if pairs.size else None,
        top_success=float(y[x == x.max()].mean()),
        random_success=float(y.mean()),
    )


@torch.inference_mode()
def score(path):
    with np.load(path) as a:
        task = str(a["task"])
        actions = a["actions"].astype(np.float32)
        lo = np.asarray(stats["min"][:6])
        hi = np.asarray(stats["max"][:6])
        actions[:, :, :6] = (actions[:, :, :6] - lo) * 2 / (hi - lo) - 1
        actions[:, :, 6] = (actions[:, :, 6] < 0).astype("float32")
        z = encode(a["history"], task)
        h = z[-1:].expand(8, -1)
        out = wm(current_latent=h, actions=torch.from_numpy(actions), stage_history_latents=z[None].expand(8, -1, -1))
        y = a["success"].astype(bool)
        pred = wm.stage_progress_reward(
            current_latent=h, predicted_next_latent=out.predicted_next, target_goal_latent=out.predicted_goal
        ).numpy()
        real = torch.cat([encode(batch, task) for batch in np.split(a["after"], 2)])
        obs = wm.stage_progress_reward(
            current_latent=h, predicted_next_latent=real, target_goal_latent=out.predicted_goal
        ).numpy()
        assert np.isfinite(pred).all() and np.isfinite(obs).all()
        return dict(
            state=str(a["initial_hash"]),
            task=task,
            demo=int(a["demo"]),
            t=int(a["t"]),
            success=y.tolist(),
            pred=pred.tolist(),
            measured=obs.tolist(),
            pred_quality=quality(pred, y),
            measured_quality=quality(obs, y),
        )


D = Path(__file__).resolve().parent
while True:
    todo = [x for x in sorted(D.glob("*/probe-*.npz")) if not x.with_suffix(".json").exists()]
    if not todo:
        if (D / "generated").exists():
            break
        if (
            time.time() - max([x.stat().st_mtime for x in D.glob("*/probe-*.npz")] + [(D / "probe.py").stat().st_mtime])
            > 1800
        ):
            raise RuntimeError("Inspect rollout progress")
        time.sleep(10)
        continue
    for path in todo:
        result = score(path)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
        tmp.replace(path.with_suffix(".json"))
        print(path.parent.name, path.name, result["pred_quality"], flush=True)
