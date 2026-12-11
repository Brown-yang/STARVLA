import importlib.util
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "StageNormalizedVLA"
    / "experiments"
    / "verify_stage_flow_warmup.py"
)
SPEC = importlib.util.spec_from_file_location("verify_stage_flow_warmup", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _post_row(**overrides):
    row = {
        "event": "train_metrics",
        "steps": 1010,
        "stage_flow_active": 1.0,
        "raw_action_loss": 0.3,
        "stage_weighted_flow_loss": 0.31,
        "stage_flow_weight_mean": 1.0,
        "stage_flow_weight_min": 0.7,
        "stage_flow_weight_max": 1.4,
        "stage_flow_weight_std": 0.2,
        "stage_proximal_loss": 0.5,
        "gradient_norm": 1.2,
    }
    row.update(overrides)
    return row


def test_verify_stage_flow_warmup_transition():
    before = {
        "event": "train_metrics",
        "steps": 1000,
        "stage_flow_active": 0.0,
        "stage_flow_weight_mean": None,
        "raw_action_loss": 0.4,
    }
    result = MODULE.verify([before, _post_row()], warmup_steps=1000)
    assert result["status"] == "passed"
    assert result["post_warmup"]["steps"] == 1010


@pytest.mark.parametrize(
    "post",
    [
        _post_row(stage_flow_active=0.0),
        _post_row(stage_flow_weight_max=4.1),
        _post_row(gradient_norm=float("nan")),
    ],
)
def test_verify_stage_flow_warmup_rejects_invalid_post_metrics(post):
    before = {
        "event": "train_metrics",
        "steps": 1000,
        "stage_flow_active": 0.0,
        "stage_flow_weight_mean": None,
        "raw_action_loss": 0.4,
    }
    with pytest.raises(ValueError):
        MODULE.verify([before, post], warmup_steps=1000)
