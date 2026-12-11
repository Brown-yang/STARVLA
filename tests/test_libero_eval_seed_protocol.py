from pathlib import Path

import numpy as np
import torch

from deployment.model_server.policy_wrapper import PolicyServerWrapper
from examples.LIBERO.eval_files.eval_seed import seed_episode
from examples.LIBERO.eval_files.jsonl_utils import append_jsonl
from examples.LIBERO.eval_files.model2libero_interface import ModelClient


class _FakeWebsocketClient:
    def __init__(self):
        self.payloads = []

    def predict_action(self, payload):
        self.payloads.append(payload)
        return {"data": {"actions": np.zeros((1, 2, 7), dtype=np.float32)}}


def _client_without_network() -> ModelClient:
    client = ModelClient.__new__(ModelClient)
    client.client = _FakeWebsocketClient()
    client.action_chunk_size = 2
    client.image_size = None
    client.unnorm_key = None
    client.use_ddim = True
    client.num_ddim_steps = 10
    client.stage_history_length = 0
    client.action_ensemble = False
    client.action_ensembler = None
    client.horizon = 0
    client.task_description = None
    from collections import deque

    client.image_history = deque(maxlen=0)
    client.stage_image_history = deque(maxlen=0)
    client.reset("task", episode_seed=123_000_000)
    return client


def test_episode_inference_seed_is_stable_across_resume_and_chunk_calls():
    client = _client_without_network()
    example = {"image": [], "lang": "task"}

    refreshed = client.step(example, step=0)
    cached = client.step(example, step=1)
    client.step(example, step=2)
    assert [p["inference_seed"] for p in client.client.payloads] == [123_000_000, 123_000_001]
    assert refreshed["policy_action_chunk"].shape == (2, 7)
    assert cached["policy_action_chunk"] is None

    client.reset("task", episode_seed=123_000_000)
    client.step(example, step=0)
    assert client.client.payloads[-1]["inference_seed"] == 123_000_000


class _RandomFramework(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def predict_action(self, examples, **kwargs):
        return {"normalized_actions": torch.randn(1, 2, 7)}


class _IdentityProcessor:
    def unapply_actions(self, actions):
        return actions


def test_server_wrapper_isolates_torch_rng_per_inference_seed():
    wrapper = PolicyServerWrapper.__new__(PolicyServerWrapper)
    wrapper._framework = _RandomFramework()
    wrapper._default_unnorm_key = "demo"
    wrapper._available_unnorm_keys = ["demo"]
    wrapper._get_processor = lambda _: _IdentityProcessor()

    torch.manual_seed(999)
    state_before = torch.random.get_rng_state().clone()
    first = wrapper.predict_action(examples=[{}], inference_seed=17)
    state_after = torch.random.get_rng_state().clone()
    second = wrapper.predict_action(examples=[{}], inference_seed=17)
    third = wrapper.predict_action(examples=[{}], inference_seed=18)

    assert torch.equal(state_before, state_after)
    assert np.array_equal(first["actions"], second["actions"])
    assert not np.array_equal(first["actions"], third["actions"])
    assert int(first["inference_seed"]) == 17


def test_episode_results_record_the_inference_seed_base():
    source = Path("examples/LIBERO/eval_files/eval_libero.py").read_text()
    assert '"episode_inference_seed_base": episode_seed' in source
    assert "seed_episode(env, episode_seed)" in source
    assert '"simulator_episode_seed": episode_seed' in source
    assert 'stage_record["predicted_stage_goal"]' in source
    assert 'stage_record["subsequent_action_chunk"]' in source


def test_episode_seed_controls_python_numpy_and_simulator_rng():
    class _Env:
        def __init__(self):
            self.seeds = []

        def seed(self, value):
            self.seeds.append(value)

    import random

    env = _Env()
    seed_episode(env, 1234)
    first = (random.random(), np.random.rand())
    seed_episode(env, 1234)
    second = (random.random(), np.random.rand())

    assert first == second
    assert env.seeds == [1234, 1234]


def test_formal_queue_fails_closed_on_inference_seed_evidence():
    source = Path("examples/StageNormalizedVLA/scripts/run_paper_training_queue.sh").read_text()
    assert 'row.get("episode_inference_seed_base") != expected_inference_seed' in source
    assert 'row.get("simulator_episode_seed") != expected_inference_seed' in source
    assert "invalid deterministic episode seeds" in source
    assert '"num_ddim_steps": 10' in source
    assert '"action_ensemble_horizon": 3' in source
    assert "invalid evaluation protocol" in source
    assert '"action_ensemble": False' in source

    runner = Path("examples/StageNormalizedVLA/scripts/run_libero_eval.sh").read_text()
    assert "--args.no-action-ensemble" in runner

    watchdog = Path("examples/StageNormalizedVLA/scripts/watch_paper_training_queue.sh").read_text()
    assert "tmux has-session" in watchdog
    assert "run_paper_training_queue.sh" in watchdog

    download_watchdog = Path(
        "examples/StageNormalizedVLA/scripts/watch_official_libero_goal_download.sh"
    ).read_text()
    assert "total_demonstrations" in download_watchdog
    assert "download_official_libero_goal.sh" in download_watchdog

    smoke = Path("examples/StageNormalizedVLA/scripts/smoke_first_stage_checkpoint.sh").read_text()
    assert 'FORMAL_RUNS="${FORMAL_RUNS:-24}"' in smoke


def test_jsonl_append_seals_a_truncated_tail(tmp_path):
    output = tmp_path / "episodes.jsonl"
    output.write_bytes(b'{"event":"episode_result"')

    append_jsonl(str(output), {"event": "episode_result", "episode_index": 7})

    lines = output.read_text().splitlines()
    assert lines[0] == '{"event":"episode_result"'
    assert __import__("json").loads(lines[1]) == {
        "event": "episode_result",
        "episode_index": 7,
    }
