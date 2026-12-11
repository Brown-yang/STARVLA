import importlib.util
import json
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "examples/StageNormalizedVLA/experiments/report_reproduction_status.py"
)
SPEC = importlib.util.spec_from_file_location("report_reproduction_status", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_status_counts_only_committed_training_and_complete_eval_grid(tmp_path):
    report = tmp_path / "paper/results/runtime_gates/official_libero_goal_hdf5.json"
    report.parent.mkdir(parents=True)
    report.write_text(
        json.dumps(
            {
                "status": "passed",
                "total_files": 10,
                "total_demonstrations": 500,
                "total_bytes": 6_373_112_875,
            }
        )
    )
    run = tmp_path / "playground/Checkpoints/qwen_gr00t_bc_baseline_seed42"
    checkpoints = run / "checkpoints"
    checkpoints.mkdir(parents=True)
    (checkpoints / "steps_100_pytorch_model.pt").write_bytes(b"model")
    (checkpoints / "steps_100_trainer_state.pt").write_bytes(b"state")
    (run / "summary.jsonl").write_text(
        json.dumps({"event": "train_metrics", "steps": 90})
        + "\n"
        + json.dumps({"event": "training_complete", "steps": 100})
        + "\n"
    )
    episodes = (
        run
        / "results/libero_goal/steps_100_pytorch_model/seed_42/episode_results.jsonl"
    )
    episodes.parent.mkdir(parents=True)
    episodes.write_text(
        "".join(
            json.dumps(
                {
                    "event": "episode_result",
                    "seed": 42,
                    "task_id": task,
                    "episode_index": episode,
                }
            )
            + "\n"
            for task in range(10)
            for episode in range(50)
        )
    )

    payload = MODULE.build(tmp_path, 100)
    assert payload["completed_training_runs"] == 1
    assert payload["completed_formal_evaluations"] == 1
    row = payload["runs"][0]
    assert row["latest_committed_checkpoint_step"] == 100
    assert row["formal_eval_unique_episodes"] == 500
    assert payload["status"] == "in_progress"
