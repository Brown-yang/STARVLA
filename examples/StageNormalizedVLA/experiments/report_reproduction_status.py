"""Write an evidence-based snapshot of the long paper reproduction queue."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


METHODS = [
    "qwen_gr00t_bc_baseline",
    "stage_condition_only",
    "fixed_horizon_wm",
    "stage_normalized_wm",
    "uniform_stage_source",
    "coarse_phase_source",
    "stage_flow_without_proximal",
    "stage_normalized_wm_full_spf",
]
SEEDS = [42, 43, 44]


def _jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(errors="ignore").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _latest_checkpoint(run_dir: Path) -> int | None:
    steps = []
    for model in run_dir.glob("checkpoints/steps_*_pytorch_model.pt"):
        match = re.fullmatch(r"steps_(\d+)_pytorch_model\.pt", model.name)
        if not match:
            continue
        step = int(match.group(1))
        state = model.with_name(f"steps_{step}_trainer_state.pt")
        if model.stat().st_size > 0 and state.is_file() and state.stat().st_size > 0:
            steps.append(step)
    return max(steps) if steps else None


def build(root: Path, max_steps: int) -> dict:
    runs = []
    completed_training = 0
    completed_evaluations = 0
    for method in METHODS:
        for seed in SEEDS:
            run_id = f"{method}_seed{seed}"
            run_dir = root / "playground/Checkpoints" / run_id
            summary = _jsonl(run_dir / "summary.jsonl")
            metrics = [row for row in summary if row.get("event") == "train_metrics"]
            complete = any(
                row.get("event") == "training_complete" and int(row.get("steps", -1)) == max_steps
                for row in summary
            )
            final_checkpoint = run_dir / f"checkpoints/steps_{max_steps}_pytorch_model.pt"
            final_state = run_dir / f"checkpoints/steps_{max_steps}_trainer_state.pt"
            complete = complete and final_checkpoint.is_file() and final_state.is_file()
            if complete:
                completed_training += 1
            episode_path = (
                run_dir
                / "results/libero_goal"
                / f"steps_{max_steps}_pytorch_model"
                / f"seed_{seed}"
                / "episode_results.jsonl"
            )
            episodes = [row for row in _jsonl(episode_path) if row.get("event") == "episode_result"]
            eval_keys = {
                (int(row["task_id"]), int(row["episode_index"]))
                for row in episodes
                if int(row.get("seed", -1)) == seed
            }
            eval_complete = len(eval_keys) == 500
            if eval_complete:
                completed_evaluations += 1
            runs.append(
                {
                    "run_id": run_id,
                    "method": method,
                    "seed": seed,
                    "latest_logged_step": max((int(row.get("steps", 0)) for row in metrics), default=0),
                    "latest_committed_checkpoint_step": _latest_checkpoint(run_dir),
                    "training_complete": complete,
                    "formal_eval_unique_episodes": len(eval_keys),
                    "formal_eval_complete": eval_complete,
                }
            )

    download_report = root / "paper/results/runtime_gates/official_libero_goal_hdf5.json"
    download = json.loads(download_report.read_text()) if download_report.exists() else {}
    return {
        "status": "complete" if completed_training == 24 and completed_evaluations == 24 else "in_progress",
        "formal_protocol": {
            "methods": len(METHODS),
            "training_seeds": SEEDS,
            "formal_runs": 24,
            "max_train_steps": max_steps,
            "tasks": 10,
            "episodes_per_task": 50,
        },
        "official_libero_goal_download": {
            "status": download.get("status", "missing"),
            "files": download.get("total_files", 0),
            "demonstrations": download.get("total_demonstrations", 0),
            "bytes": download.get("total_bytes", 0),
            "evidence": str(download_report),
        },
        "completed_training_runs": completed_training,
        "completed_formal_evaluations": completed_evaluations,
        "runs": runs,
        "known_external_gaps": [
            "DOBOT Nova2 hardware and physical trials are unavailable",
            "PDF does not provide aligned rollout oracle stages or define stage error",
            "PDF does not enumerate its multi-stage task subset",
            "Original hosted Qwen3-VL annotation API outputs/timing were not supplied",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--max-steps", type=int, default=100000)
    parser.add_argument("--output", type=Path, default=Path("paper/results/runtime_gates/reproduction_status.json"))
    args = parser.parse_args(argv)
    payload = build(args.root, args.max_steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps({key: payload[key] for key in ("status", "completed_training_runs", "completed_formal_evaluations")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
