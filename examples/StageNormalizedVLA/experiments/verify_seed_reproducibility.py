#!/usr/bin/env python3
"""Compare the same logged step from two independently started training runs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load_step(path: Path, step: int) -> dict:
    matches = []
    for line in path.read_text(errors="ignore").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if int(row.get("steps", -1)) == step:
            matches.append(row)
    if len(matches) != 1:
        raise ValueError(f"expected exactly one step {step} row in {path}, found {len(matches)}")
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reference = load_step(args.reference, args.step)
    candidate = load_step(args.candidate, args.step)
    tolerances = {"action_dit_loss": 1e-7, "gradient_norm": 1e-3}
    comparisons = {}
    for metric, tolerance in tolerances.items():
        left = float(reference[metric])
        right = float(candidate[metric])
        delta = abs(left - right)
        if not (math.isfinite(left) and math.isfinite(right)) or delta > tolerance:
            raise ValueError(
                f"seed reproducibility failed for {metric}: {left} vs {right}, "
                f"delta={delta}, tolerance={tolerance}"
            )
        comparisons[metric] = {
            "reference": left,
            "candidate": right,
            "absolute_delta": delta,
            "tolerance": tolerance,
        }

    payload = {
        "status": "passed",
        "step": args.step,
        "reference_summary": str(args.reference),
        "candidate_summary": str(args.candidate),
        "comparisons": comparisons,
        "interpretation": "same seed, independent process starts",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
