import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "StageNormalizedVLA"
    / "experiments"
    / "aggregate_libero_bootstrap.py"
)
SPEC = importlib.util.spec_from_file_location("aggregate_libero_bootstrap", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _rows():
    return [
        {
            "event": "episode_result",
            "checkpoint": "model.pt",
            "seed": seed,
            "task_id": task,
            "task": f"task {task}",
            "episode_index": episode,
            "success": episode < 30,
        }
        for seed in (42, 43, 44)
        for task in range(10)
        for episode in range(50)
    ]


def _write(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_strict_bootstrap_accepts_complete_grid(tmp_path):
    source = tmp_path / "episode_results.jsonl"
    output = tmp_path / "result.json"
    _write(source, _rows())
    assert MODULE.main(
        [
            "--input",
            str(source),
            "--method",
            "test_method",
            "--output",
            str(output),
            "--bootstrap-samples",
            "200",
        ]
    ) == 0
    result = json.loads(output.read_text())["all_tasks"]
    assert result["eval_episodes"] == 1500
    assert result["macro_success_rate"] == pytest.approx(0.6)
    assert result["ci_low"] <= 0.6 <= result["ci_high"]
    assert set(result["per_task"]) == {str(task) for task in range(10)}
    assert all(item["eval_episodes"] == 150 for item in result["per_task"].values())
    assert all(item["success_rate"] == pytest.approx(0.6) for item in result["per_task"].values())


def test_strict_bootstrap_rejects_missing_episode(tmp_path):
    source = tmp_path / "episode_results.jsonl"
    _write(source, _rows()[:-1])
    with pytest.raises(ValueError, match="Expected 50 episodes"):
        MODULE.main(
            [
                "--input",
                str(source),
                "--method",
                "test_method",
                "--output",
                str(tmp_path / "result.json"),
                "--bootstrap-samples",
                "10",
            ]
        )


def test_reader_deduplicates_and_ignores_malformed_row(tmp_path):
    source = tmp_path / "episode_results.jsonl"
    row = _rows()[0]
    source.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n" + "{truncated\n")
    assert MODULE._read_episode_rows([str(source)]) == [row]
