"""Verify the live SG-Prox reward-weighting transition around its warmup."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def verify(rows: list[dict[str, Any]], warmup_steps: int) -> dict[str, Any]:
    metrics = [row for row in rows if row.get("event") == "train_metrics"]
    before = [row for row in metrics if int(row["steps"]) <= warmup_steps]
    after = [row for row in metrics if int(row["steps"]) > warmup_steps]
    if not before:
        raise ValueError(f"No train metric at or before warmup={warmup_steps}")
    if not after:
        raise ValueError(f"No train metric after warmup={warmup_steps}")

    pre = before[-1]
    post = after[0]
    if float(pre.get("stage_flow_active", -1)) != 0.0:
        raise ValueError(f"Stage flow unexpectedly active before warmup: {pre}")
    if pre.get("stage_flow_weight_mean") is not None:
        raise ValueError(f"Stage-flow weights unexpectedly logged before warmup: {pre}")
    if float(post.get("stage_flow_active", 0)) != 1.0:
        raise ValueError(f"Stage flow did not activate after warmup: {post}")

    required_finite = (
        "raw_action_loss",
        "stage_weighted_flow_loss",
        "stage_flow_weight_mean",
        "stage_flow_weight_min",
        "stage_flow_weight_max",
        "stage_flow_weight_std",
        "stage_proximal_loss",
        "gradient_norm",
    )
    for key in required_finite:
        value = post.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"Missing/non-finite post-warmup metric {key}={value!r}")
    weight_min = float(post["stage_flow_weight_min"])
    weight_max = float(post["stage_flow_weight_max"])
    if not 0.25 - 1e-6 <= weight_min <= weight_max <= 4.0 + 1e-6:
        raise ValueError(f"Weights outside configured clamp [0.25, 4.0]: {weight_min}..{weight_max}")

    return {
        "status": "passed",
        "warmup_steps": warmup_steps,
        "pre_warmup": {key: pre.get(key) for key in ("steps", "stage_flow_active", "raw_action_loss")},
        "post_warmup": {key: post.get(key) for key in ("steps", "stage_flow_active", *required_finite)},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows = []
    for line in Path(args.summary).read_text(errors="ignore").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    result = verify(rows, args.warmup_steps)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
