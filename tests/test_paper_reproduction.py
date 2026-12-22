import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from omegaconf import OmegaConf

from examples.StageNormalizedVLA.experiments import compare_rollouts as compare
from examples.StageNormalizedVLA.experiments import eval_rlbench as rl
from examples.StageNormalizedVLA.experiments import train_paper as train
from starVLA.dataloader.stage_annotations import StageAnnotationIndex


@pytest.mark.parametrize("suite,dim", [("libero_goal", 7), ("libero_10", 7), ("libero_spatial", 7), ("libero_object", 7), ("rlbench_contact_rich", 8)])
def test_paired_effective_configs(suite, dim):
    def effective(variant, *flags):
        args = train.parser().parse_args([suite, variant, "--bc-checkpoint", "same.pt", *flags])
        base, _, opts = train.recipe(args)
        return OmegaConf.merge(OmegaConf.load(base), OmegaConf.from_dotlist(
            [f"{k}={json.dumps(v)}" for k, v in opts.items()]))
    end = effective("endpoint")
    assert end.datasets.vla_data.data_mix == suite
    for h in train.HORIZONS:
        fixed = effective("fixed", "--horizon", str(h))
        assert fixed.framework.stage_world_model.target_mode == "fixed_horizon"
        assert end.framework.stage_world_model.target_mode == "stage_completion"
        assert fixed.datasets.vla_data.fixed_horizon_target.horizon == h
        assert fixed.datasets.vla_data.matched_target_max_horizon == end.datasets.vla_data.matched_target_max_horizon == 32
        assert fixed.trainer == end.trainer
        assert fixed.framework.action_model == end.framework.action_model
        assert fixed.framework.action_model.action_dim == dim
        assert fixed.framework.action_model.action_horizon == 8
        assert fixed.framework.qwenvl == end.framework.qwenvl
        assert fixed.framework.stage_world_model.use_stage_condition and end.framework.stage_world_model.use_stage_condition
        assert fixed.framework.stage_world_model.use_stage_tracker and end.framework.stage_world_model.use_stage_tracker
        assert fixed.datasets.vla_data.stage_history == end.datasets.vla_data.stage_history
        assert not fixed.framework.stage_flow_optimization.enabled and not end.framework.stage_flow_optimization.enabled


def test_target_filter_has_no_missing_endpoint_or_clamped_tail():
    index = StageAnnotationIndex([dict(trajectory_id=0, stage_id=0, start=0, end=3),
                                  dict(trajectory_id=0, stage_id=1, start=5, end=8),
                                  dict(trajectory_id=1, stage_id=0, start=0, end=100)])
    steps = [(t, s) for t in (0, 1) for s in range(9)]
    assert index.matched_steps(steps, {0: 9, 1: 9}, 3) == [(0, n) for n in (0, 1, 2, 3, 5)]


def frame():
    image = np.tile(np.arange(32, dtype=np.uint8), (16, 1))
    rgb = np.repeat(image[:, :, None], 3, axis=2)
    return SimpleNamespace(front_rgb=rgb, wrist_rgb=rgb[::-1])


def evaluation(tmp_path, reward=1, terminal=True):
    task = Mock()
    task.variation_count.return_value = 3
    task.reset.return_value = (["stack the blocks"], frame())
    task.step.return_value = (frame(), reward, terminal)
    env = Mock()
    env.get_task.return_value = task
    policy = Mock()
    policy.client.get_server_metadata.return_value = {"ckpt_path": "test.pt"}
    policy.step.return_value = dict(inference_refreshed=True, policy_diagnostics={"predicted_stage_id": 2},
                                    action_vector=[0, 0, 0, 0, 0, 0, 2, 0.8], inference_latency_ms=2.)
    args = SimpleNamespace(output=tmp_path, tasks=["stack_blocks"], seed=8, resolution=16, videos=True,
                           max_steps=2, start_episode=1, episodes=1)
    return args, env, task, policy


def test_evaluation_resume_video_and_comparison(tmp_path):
    args, env, task, policy = evaluation(tmp_path)
    classes = {"stack_blocks": object}
    factory = Mock(return_value=env)
    rl.evaluate(args, factory, policy, classes, ArithmeticError)
    rl.evaluate(args, factory, policy, classes, ArithmeticError)
    factory.assert_called_once_with(args.resolution)
    env.shutdown.assert_called_once()
    task.reset.assert_called_once()
    task.set_variation.assert_called_once_with(1)
    assert list(task.step.call_args.args[0]) == [0, 0, 0, 0, 0, 0, 1, 1]
    fixed = compare.load_episodes(tmp_path)
    key, row = next(iter(fixed.items()))
    assert row["steps"] == 1 and row["success"] and row["stage_predictions"][0]["predicted_stage_id"] == 2
    endpoint = {key: {**row, "success": False}}
    assert next(compare.paired_rows(fixed, endpoint))["delta_pp"] == -100
    compare.filmstrip([tmp_path]*2, [row]*2, [0, 1], tmp_path / "strip.png")
    assert (tmp_path / "strip.png").stat().st_size > 0
    with pytest.raises(ValueError, match="Different initial_state"):
        list(compare.paired_rows(fixed, {key: {**row, "initial_state_sha256": "other"}}))
    with pytest.raises(ValueError, match="Reset sets differ"):
        list(compare.paired_rows(fixed, {}))
    policy.client.get_server_metadata.return_value = {"ckpt_path": "different.pt"}
    with pytest.raises(ValueError, match="Different checkpoint"):
        rl.evaluate(args, factory, policy, classes, ArithmeticError)


@pytest.mark.parametrize("done,reason,steps", [(True, "terminated", 1), (False, "timeout", 2)])
def test_stop_reason_uses_sparse_success(tmp_path, done, reason, steps):
    args, env, task, policy = evaluation(tmp_path, 0, done)
    row = rl.rollout(task, policy, "stack_blocks", 1, args, None, ArithmeticError)
    assert not row["success"] and (row["stop_reason"], row["steps"]) == (reason, steps)
    task.step.side_effect = ArithmeticError()
    assert rl.rollout(task, policy, "stack_blocks", 1, args, None, ArithmeticError)["stop_reason"] == "invalid_sim_action"
    blank = np.zeros((8, 8, 3), dtype=np.uint8)
    task.reset.return_value = (["stack the blocks"], SimpleNamespace(front_rgb=blank, wrist_rgb=blank))
    with pytest.raises(RuntimeError, match="blank RGB"):
        rl.rollout(task, policy, "stack_blocks", 1, args, None, ArithmeticError)
    with pytest.raises(ValueError):
        rl.absolute_action(np.zeros(7))
    with pytest.raises(ValueError, match="quaternion"):
        rl.absolute_action(np.zeros(8))


def test_each_reset_has_its_own_environment(tmp_path):
    args, first, _, policy = evaluation(tmp_path)
    _, second, _, _ = evaluation(tmp_path)
    args.episodes = 2
    args.videos = False
    factory = Mock(side_effect=[first, second])
    rl.evaluate(args, factory, policy, {"stack_blocks": object}, ArithmeticError)
    for env in (first, second):
        env.launch.assert_called_once()
        env.shutdown.assert_called_once()
        env.get_task.return_value.reset.assert_called_once()
    assert len(compare.load_episodes(tmp_path)) == 2
