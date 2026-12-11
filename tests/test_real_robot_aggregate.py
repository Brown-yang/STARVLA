import importlib.util
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "StageNormalizedVLA"
    / "experiments"
    / "aggregate_real_robot.py"
)
SPEC = importlib.util.spec_from_file_location("aggregate_real_robot", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _rows():
    return [
        {
            "event": "real_robot_trial",
            "task": task,
            "trial_index": trial,
            "success": trial < successes,
            "completed_stages": stage_mean,
            "checkpoint_sha256": "a" * 64,
        }
        for task, successes, stage_mean in (
            ("pick_and_place", 8, 5.6),
            ("object_to_container", 7, 5.2),
        )
        for trial in range(10)
    ]


def test_real_robot_strict_aggregate():
    result = MODULE.aggregate(_rows())
    assert result["overall"]["trials"] == 20
    assert result["overall"]["success_rate"] == pytest.approx(0.75)
    assert result["overall"]["avg_completed_stages"] == pytest.approx(5.4)


def test_real_robot_rejects_missing_or_duplicate_trials():
    with pytest.raises(ValueError, match="missing"):
        MODULE.aggregate(_rows()[:-1])
    duplicate = _rows() + [_rows()[0]]
    with pytest.raises(ValueError, match="Duplicate"):
        MODULE.aggregate(duplicate)


def test_real_robot_rejects_invalid_stage_count():
    rows = _rows()
    rows[0]["completed_stages"] = 7
    with pytest.raises(ValueError, match=r"\[0, 6\]"):
        MODULE.aggregate(rows)


def test_real_robot_requires_boolean_success_and_one_checkpoint_hash():
    rows = _rows()
    rows[0]["success"] = "false"
    with pytest.raises(ValueError, match="JSON boolean"):
        MODULE.aggregate(rows)
    rows = _rows()
    rows[0]["checkpoint_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="one valid lowercase"):
        MODULE.aggregate(rows)
