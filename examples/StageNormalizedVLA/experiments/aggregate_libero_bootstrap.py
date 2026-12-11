"""Aggregate LIBERO episode logs with a stratified bootstrap confidence interval.

The final paper protocol fixes the ten LIBERO-Goal tasks and reports 50
rollouts per task for three seeds.  We therefore resample episodes within each
fixed task and resample seeds, then macro-average task success rates.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any


def _read_episode_rows(paths: list[str]) -> list[dict[str, Any]]:
    deduplicated: dict[tuple[str, int, int, int], dict[str, Any]] = {}
    for raw_path in paths:
        path = Path(raw_path)
        candidates = sorted(path.glob("**/episode_results.jsonl")) if path.is_dir() else [path]
        for candidate in candidates:
            with open(candidate) as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        print(f"warning: ignoring malformed JSONL row {candidate}:{line_number}: {exc}")
                        continue
                    if row.get("event") != "episode_result":
                        continue
                    key = (
                        str(row.get("checkpoint", "")),
                        int(row["seed"]),
                        int(row["task_id"]),
                        int(row["episode_index"]),
                    )
                    deduplicated[key] = row
    return list(deduplicated.values())


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def aggregate(
    rows: list[dict[str, Any]],
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
    task_ids: set[int] | None = None,
) -> dict[str, Any]:
    grouped: dict[tuple[int, int], list[float]] = {}
    task_names: dict[int, str] = {}
    for row in rows:
        task_id = int(row["task_id"])
        if task_ids is not None and task_id not in task_ids:
            continue
        seed = int(row["seed"])
        grouped.setdefault((seed, task_id), []).append(float(bool(row["success"])))
        task_names[task_id] = str(row.get("task", task_id))

    seeds = sorted({key[0] for key in grouped})
    tasks = sorted({key[1] for key in grouped})
    if not seeds or not tasks:
        raise ValueError("No episode_result rows matched the requested scope")
    missing = [(seed, task) for seed in seeds for task in tasks if (seed, task) not in grouped]
    if missing:
        raise ValueError(f"Incomplete seed/task grid; missing {missing}")

    point = sum(sum(grouped[(seed, task)]) / len(grouped[(seed, task)]) for seed in seeds for task in tasks)
    point /= len(seeds) * len(tasks)

    rng = random.Random(bootstrap_seed)
    draws: list[float] = []
    for _ in range(bootstrap_samples):
        sampled_seeds = rng.choices(seeds, k=len(seeds))
        macro = 0.0
        for seed in sampled_seeds:
            for task in tasks:
                episodes = grouped[(seed, task)]
                macro += sum(rng.choices(episodes, k=len(episodes))) / len(episodes)
        draws.append(macro / (len(sampled_seeds) * len(tasks)))

    per_task = {}
    for task in tasks:
        task_draws = []
        task_rng = random.Random(bootstrap_seed + task + 1)
        for _ in range(bootstrap_samples):
            sampled_seeds = task_rng.choices(seeds, k=len(seeds))
            value = 0.0
            for seed in sampled_seeds:
                episodes = grouped[(seed, task)]
                value += sum(task_rng.choices(episodes, k=len(episodes))) / len(episodes)
            task_draws.append(value / len(sampled_seeds))
        task_point = sum(sum(grouped[(seed, task)]) / len(grouped[(seed, task)]) for seed in seeds)
        task_point /= len(seeds)
        per_task[str(task)] = {
            "task": task_names[task],
            "eval_episodes": sum(len(grouped[(seed, task)]) for seed in seeds),
            "success_rate": task_point,
            "ci_low": _quantile(task_draws, 0.025),
            "ci_high": _quantile(task_draws, 0.975),
        }

    return {
        "seeds": seeds,
        "tasks": tasks,
        "task_names": {str(key): task_names[key] for key in tasks},
        "eval_episodes": sum(len(values) for values in grouped.values()),
        "successes": int(sum(sum(values) for values in grouped.values())),
        "macro_success_rate": point,
        "ci_low": _quantile(draws, 0.025),
        "ci_high": _quantile(draws, 0.975),
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": bootstrap_seed,
        "per_task": per_task,
        "episodes_per_seed_task": {
            f"seed_{seed}/task_{task}": len(grouped[(seed, task)])
            for seed in seeds
            for task in tasks
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-tasks", type=int, default=10)
    parser.add_argument("--expected-episodes", type=int, default=50)
    parser.add_argument("--expected-seeds", type=int, default=3)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    parser.add_argument("--multi-stage-task-id", action="append", type=int, default=[])
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args(argv)

    rows = _read_episode_rows(args.input)
    result = aggregate(
        rows,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    counts = list(result["episodes_per_seed_task"].values())
    if not args.allow_incomplete:
        if len(result["tasks"]) != args.expected_tasks:
            raise ValueError(f"Expected {args.expected_tasks} tasks, found {len(result['tasks'])}")
        if len(result["seeds"]) != args.expected_seeds:
            raise ValueError(f"Expected {args.expected_seeds} seeds, found {len(result['seeds'])}")
        if any(count != args.expected_episodes for count in counts):
            raise ValueError(
                f"Expected {args.expected_episodes} episodes per seed/task; "
                f"observed range {min(counts)}..{max(counts)}"
            )

    payload: dict[str, Any] = {"method": args.method, "all_tasks": result}
    if args.multi_stage_task_id:
        payload["multi_stage"] = aggregate(
            rows,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
            task_ids=set(args.multi_stage_task_id),
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".csv":
        with open(output, "w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["method", "scope", "seeds", "tasks", "eval_episodes", "success_rate", "ci_low", "ci_high"],
            )
            writer.writeheader()
            for scope in ("all_tasks", "multi_stage"):
                if scope not in payload:
                    continue
                item = payload[scope]
                writer.writerow(
                    {
                        "method": args.method,
                        "scope": scope,
                        "seeds": len(item["seeds"]),
                        "tasks": len(item["tasks"]),
                        "eval_episodes": item["eval_episodes"],
                        "success_rate": f"{item['macro_success_rate']:.6f}",
                        "ci_low": f"{item['ci_low']:.6f}",
                        "ci_high": f"{item['ci_high']:.6f}",
                    }
                )
    else:
        output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
