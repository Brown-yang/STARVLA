import csv
import importlib.util
import json
import re
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "StageNormalizedVLA"
    / "experiments"
    / "build_final_paper_tables.py"
)
SPEC = importlib.util.spec_from_file_location("build_final_paper_tables", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _write_method(root: Path, method: str, episodes: int = 1500) -> None:
    counts = {f"seed_{seed}/task_{task}": 50 for seed in (42, 43, 44) for task in range(10)}
    payload = {
        "method": method,
        "all_tasks": {
            "seeds": [42, 43, 44],
            "tasks": list(range(10)),
            "eval_episodes": episodes,
            "macro_success_rate": 0.6,
            "ci_low": 0.55,
            "ci_high": 0.65,
            "bootstrap_samples": 10_000,
            "episodes_per_seed_task": counts,
            "per_task": {
                str(task): {
                    "task": f"task {task}",
                    "eval_episodes": 150,
                    "success_rate": 0.6,
                    "ci_low": 0.5,
                    "ci_high": 0.7,
                }
                for task in range(10)
            },
        },
    }
    (root / f"{method}_bootstrap.json").write_text(json.dumps(payload))


def _all_methods() -> set[str]:
    return {method for rows in MODULE.TABLES.values() for _, method in rows}


def test_build_final_paper_tables_requires_and_writes_all_rows(tmp_path):
    for method in _all_methods():
        _write_method(tmp_path, method)
    output = tmp_path / "out"
    paths = MODULE.build(tmp_path, output)
    assert {path.name for path in paths} == {
        "table2_libero_goal.csv",
        "table3_ablations.csv",
        "figure5_per_task_libero_goal.csv",
    }
    assert len((output / "table2_libero_goal.csv").read_text().splitlines()) == 6
    assert len((output / "table3_ablations.csv").read_text().splitlines()) == 9
    assert len((output / "figure5_per_task_libero_goal.csv").read_text().splitlines()) == 51
    with (output / "table2_libero_goal.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    bc = next(row for row in rows if row["artifact_id"] == "qwen_gr00t_bc_baseline")
    assert bc["paper_reported_success_rate"] == "0.551000"
    assert bc["reproduction_minus_paper"] == "0.049000"
    assert bc["multi_stage_success_rate"] == ""
    assert bc["paper_reported_multi_stage_success_rate"] == "0.436000"
    assert bc["stage_error"] == ""
    assert bc["paper_reported_stage_error"] == "0.420000"
    assert "does not enumerate" in bc["unresolved_metrics_reason"]


def test_build_final_paper_tables_rejects_partial_method(tmp_path):
    methods = _all_methods()
    for method in methods:
        _write_method(tmp_path, method, episodes=1499 if method == "fixed_horizon_wm" else 1500)
    with pytest.raises(ValueError, match="expected 1500 episodes"):
        MODULE.build(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out" / "table2_libero_goal.csv").exists()


def _bash_array(script: Path, name: str) -> set[str]:
    match = re.search(rf"{name}=\(\n(.*?)\n\)", script.read_text(), re.DOTALL)
    assert match is not None
    return {
        line.split("#", 1)[0].strip()
        for line in match.group(1).splitlines()
        if line.split("#", 1)[0].strip()
    }


def test_final_table_methods_match_persistent_queue_and_dispatcher():
    root = Path(__file__).resolve().parents[1]
    table_methods = _all_methods()
    queue_methods = _bash_array(
        root / "examples/StageNormalizedVLA/scripts/run_paper_training_queue.sh",
        "EXPERIMENTS",
    ) | {"stage_normalized_wm_full_spf"}
    dispatcher_methods = _bash_array(
        root / "examples/StageNormalizedVLA/scripts/train_stage_vla.sh",
        "EXPERIMENTS",
    )
    assert queue_methods == table_methods
    assert table_methods <= dispatcher_methods


def test_persistent_queue_uses_three_independent_seed_matched_checkpoints():
    root = Path(__file__).resolve().parents[1]
    script = (
        root / "examples/StageNormalizedVLA/scripts/run_paper_training_queue.sh"
    ).read_text()
    assert 'TRAIN_SEEDS="${TRAIN_SEEDS:-42 43 44}"' in script
    assert 'run_id="${experiment}_seed${train_seed}"' in script
    assert 'formal_bc_run_id="qwen_gr00t_bc_baseline_seed${train_seed}"' in script
    assert 'SEED="$train_seed"' in script
    assert 'evaluate_checkpoint "$experiment" "$final_checkpoint" "$train_seed"' in script
    assert 'seed_${train_seed}/episode_results.jsonl' in script
    assert "EVAL_SEEDS" not in script
