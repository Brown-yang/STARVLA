"""Build the checkpoint success curve used for the Figure 6(c) reproduction."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


COLUMNS = [
    "experiment",
    "seed",
    "checkpoint_step",
    "training_progress",
    "tasks",
    "episodes_per_task",
    "success_rate",
    "artifact_path",
]


def summarize(path: Path, *, method: str, seed: int, step: int, max_step: int, trials: int):
    rows = []
    for line in path.read_text(errors="ignore").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("event") == "episode_result" and int(row.get("seed", -1)) == seed:
            if int(row.get("episode_index", -1)) < trials:
                rows.append(row)
    keys = {(int(row["task_id"]), int(row["episode_index"])) for row in rows}
    counts = Counter(int(row["task_id"]) for row in rows)
    if len(rows) != 10 * trials or len(keys) != 10 * trials:
        raise ValueError(f"incomplete curve evaluation {path}: rows={len(rows)}, unique={len(keys)}")
    if set(counts) != set(range(10)) or any(count != trials for count in counts.values()):
        raise ValueError(f"invalid task grid {path}: {dict(counts)}")
    expected_protocol = {
        "use_ddim": True,
        "num_ddim_steps": 10,
        "action_ensemble": False,
        "action_ensemble_horizon": 3,
        "max_policy_steps": 300,
        "stabilization_steps": 10,
    }
    for row in rows:
        expected_episode_seed = (
            seed * 1_000_000
            + int(row["task_id"]) * 10_000
            + int(row["episode_index"]) * 100
        )
        if row.get("episode_inference_seed_base") != expected_episode_seed:
            raise ValueError(f"invalid inference seed in {path}: {row}")
        if row.get("simulator_episode_seed") != expected_episode_seed:
            raise ValueError(f"invalid simulator seed in {path}: {row}")
        mismatches = {
            key: (row.get(key), expected)
            for key, expected in expected_protocol.items()
            if row.get(key) != expected
        }
        if mismatches:
            raise ValueError(f"invalid evaluation protocol in {path}: {mismatches}")
    return {
        "experiment": method,
        "seed": seed,
        "checkpoint_step": step,
        "training_progress": f"{step / max_step:.6f}",
        "tasks": 10,
        "episodes_per_task": trials,
        "success_rate": f"{sum(bool(row['success']) for row in rows) / len(rows):.6f}",
        "artifact_path": str(path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", default="playground/Checkpoints")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["stage_flow_without_proximal", "stage_normalized_wm_full_spf"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--steps", nargs="+", type=int, default=[20000, 40000, 60000, 80000, 100000])
    parser.add_argument("--max-step", type=int, default=100000)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--output", default="paper/results/flow_stability_curve.csv")
    args = parser.parse_args(argv)

    root = Path(args.run_root)
    rows = []
    for method in args.methods:
        for seed in args.seeds:
            for step in args.steps:
                path = (
                    root
                    / f"{method}_seed{seed}"
                    / "results/libero_goal"
                    / f"steps_{step}_pytorch_model"
                    / f"seed_{seed}"
                    / "episode_results.jsonl"
                )
                if not path.is_file():
                    raise FileNotFoundError(path)
                rows.append(
                    summarize(
                        path,
                        method=method,
                        seed=seed,
                        step=step,
                        max_step=args.max_step,
                        trials=args.trials,
                    )
                )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} checkpoint-curve rows to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
