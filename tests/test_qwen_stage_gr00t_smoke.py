import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch


class _FakeVLMInterface(torch.nn.Module):
    def __init__(self, hidden_size=8, seq_len=5):
        super().__init__()
        self.model = SimpleNamespace(config=SimpleNamespace(hidden_size=hidden_size))
        self.hidden_size = hidden_size
        self.seq_len = seq_len

    def build_qwenvl_inputs(self, images, instructions):
        return {
            "attention_mask": torch.ones(len(images), self.seq_len, dtype=torch.long),
        }

    def forward(self, attention_mask=None, **kwargs):
        batch_size = attention_mask.shape[0]
        base = torch.arange(
            batch_size * self.seq_len * self.hidden_size,
            dtype=torch.float32,
        ).view(batch_size, self.seq_len, self.hidden_size)
        base = base / base.numel()
        return SimpleNamespace(hidden_states=[base])


class _FakeActionHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        vl_embs,
        actions,
        state=None,
        encoder_attention_mask=None,
        sample_weight=None,
        reference_model=None,
        reference_vl_embs=None,
        reference_encoder_attention_mask=None,
        proximal_weight=0.0,
        return_details=False,
    ):
        self.last_conditioned_length = vl_embs.shape[1]
        self.last_reference_length = reference_vl_embs.shape[1] if reference_vl_embs is not None else None
        per_sample = (actions.float() ** 2).mean(dim=(1, 2)) * self.scale
        if sample_weight is not None:
            flow_loss = (per_sample * sample_weight.float()).mean()
        else:
            flow_loss = per_sample.mean()

        prox = None
        loss = flow_loss
        if reference_model is not None and proximal_weight > 0:
            prox = (vl_embs.float() ** 2).mean() * 0.01
            loss = loss + float(proximal_weight) * prox

        if return_details:
            out = {"loss": loss, "flow_loss": flow_loss, "per_sample_flow_loss": per_sample}
            if prox is not None:
                out["proximal_loss"] = prox
            return out
        return loss

    @torch.no_grad()
    def predict_action(
        self,
        vl_embs,
        state=None,
        encoder_attention_mask=None,
        num_inference_timesteps=None,
    ):
        self.last_num_inference_timesteps = num_inference_timesteps
        return torch.zeros(vl_embs.shape[0], 4, 3, dtype=vl_embs.dtype, device=vl_embs.device)


class QwenStageGR00TSmokeTest(unittest.TestCase):
    def test_reference_snapshot_uses_loaded_action_policy(self):
        try:
            from omegaconf import OmegaConf
            import starVLA.model.framework.VLM4A.QwenStageGR00T as qsg
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional project dependency not installed: {exc.name}")

        cfg = OmegaConf.create(
            {
                "framework": {
                    "name": "QwenStageGR00T",
                    "qwenvl": {"base_vlm": "mock-qwen", "attn_implementation": "eager", "vl_hidden_dim": 8},
                    "action_model": {
                        "action_dim": 3,
                        "state_dim": 0,
                        "action_horizon": 4,
                        "diffusion_model_cfg": {"cross_attention_dim": 8},
                    },
                    "stage_world_model": {"num_stages": 4, "hidden_dim": 16},
                    "stage_flow_optimization": {
                        "enabled": True,
                        "use_reference_action_head": True,
                        "reward_warmup_steps": 10,
                    },
                },
                "datasets": {"vla_data": {}},
                "trainer": {"learning_rate": {"base": 1e-4}},
            }
        )
        with (
            mock.patch.object(qsg, "get_vlm_model", return_value=_FakeVLMInterface()),
            mock.patch.object(qsg, "get_action_model", return_value=_FakeActionHead()),
        ):
            model = qsg.Qwen_Stage_GR00T(config=cfg)
        model.action_model.scale.data.fill_(3.0)
        model.initialize_reference_policy(from_pretrained=True)
        self.assertEqual(model.action_model_ref.scale.item(), 3.0)
        self.assertTrue(model._reference_initialized_from_pretrained)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.action_model_ref.parameters()))
        self.assertIsNone(model._stage_flow_weights(torch.tensor([0.0, 1.0])))
        model.set_training_step(10)
        self.assertIsNotNone(model._stage_flow_weights(torch.tensor([0.0, 1.0])))

    def test_forward_emits_stage_and_spf_metrics_with_mocks(self):
        try:
            from omegaconf import OmegaConf
            import starVLA.model.framework.VLM4A.QwenStageGR00T as qsg
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional project dependency not installed: {exc.name}")

        cfg = OmegaConf.create(
            {
                "framework": {
                    "name": "QwenStageGR00T",
                    "qwenvl": {
                        "base_vlm": "mock-qwen",
                        "attn_implementation": "eager",
                        "vl_hidden_dim": 8,
                    },
                    "action_model": {
                        "action_model_type": "DiT-B",
                        "action_dim": 3,
                        "state_dim": 2,
                        "action_horizon": 4,
                        "repeated_diffusion_steps": 2,
                        "diffusion_model_cfg": {"cross_attention_dim": 8},
                    },
                    "stage_world_model": {
                        "num_stages": 4,
                        "hidden_dim": 16,
                        "num_stage_tokens": 1,
                        "action_conditioning": True,
                        "loss_weight": 0.1,
                        "stage_tracker_loss_weight": 0.05,
                        "use_stage_tracker": True,
                    },
                    "stage_flow_optimization": {
                        "enabled": True,
                        "reward_weighting": True,
                        "beta": 1.0,
                        "weight_min": 0.25,
                        "weight_max": 4.0,
                        "proximal_weight": 0.5,
                        "use_reference_action_head": True,
                    },
                },
                "datasets": {"vla_data": {}},
                "trainer": {"learning_rate": {"base": 1e-4}},
            }
        )

        examples = []
        for idx in range(2):
            examples.append(
                {
                    "image": [np.zeros((8, 8, 3), dtype=np.uint8)],
                    "lang": "pick the object",
                    "action": np.ones((4, 3), dtype=np.float32) * (idx + 1),
                    "state": np.zeros((1, 2), dtype=np.float32),
                    "stage_id": idx + 1,
                    "stage_goal_latent": np.ones((8,), dtype=np.float32) * 0.5,
                    "fixed_horizon_latent": np.ones((8,), dtype=np.float32) * 0.75,
                    "stage_history_image": [
                        [np.zeros((8, 8, 3), dtype=np.uint8)],
                        [np.ones((8, 8, 3), dtype=np.uint8)],
                    ],
                }
            )

        with (
            mock.patch.object(qsg, "get_vlm_model", return_value=_FakeVLMInterface()),
            mock.patch.object(qsg, "get_action_model", return_value=_FakeActionHead()),
            mock.patch.object(qsg.torch, "autocast", lambda *args, **kwargs: contextlib.nullcontext()),
        ):
            model = qsg.Qwen_Stage_GR00T(config=cfg)
            out = model.forward(examples)

        self.assertEqual(model.action_model.last_conditioned_length, 6)
        self.assertEqual(model.action_model.last_reference_length, 5)

        for key in (
            "action_loss",
            "raw_action_loss",
            "stage_weighted_flow_loss",
            "stage_loss",
            "stage_tracker_loss",
            "stage_dynamics_loss",
            "stage_progress_reward",
            "stage_flow_weight_mean",
            "stage_flow_weight_min",
            "stage_flow_weight_max",
            "stage_flow_weight_std",
            "stage_proximal_loss",
            "stage_id_mean",
        ):
            self.assertIn(key, out)
            self.assertTrue(torch.is_tensor(out[key]))
            self.assertEqual(out[key].numel(), 1)

    def test_fixed_horizon_target_mode_uses_fixed_target(self):
        try:
            from omegaconf import OmegaConf
            import starVLA.model.framework.VLM4A.QwenStageGR00T as qsg
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional project dependency not installed: {exc.name}")

        cfg = OmegaConf.create(
            {
                "framework": {
                    "name": "QwenStageGR00T",
                    "qwenvl": {"base_vlm": "mock-qwen", "attn_implementation": "eager", "vl_hidden_dim": 8},
                    "action_model": {
                        "action_model_type": "DiT-B",
                        "action_dim": 3,
                        "state_dim": 0,
                        "action_horizon": 4,
                        "repeated_diffusion_steps": 1,
                        "diffusion_model_cfg": {"cross_attention_dim": 8},
                    },
                    "stage_world_model": {
                        "target_mode": "fixed_horizon",
                        "num_stages": 4,
                        "hidden_dim": 16,
                        "num_stage_tokens": 1,
                        "action_conditioning": True,
                        "loss_weight": 0.1,
                        "stage_tracker_loss_weight": 0.0,
                        "fixed_horizon_latent_key": "fixed_horizon_latent",
                    },
                    "stage_flow_optimization": {"enabled": False},
                },
                "datasets": {"vla_data": {}},
                "trainer": {"learning_rate": {"base": 1e-4}},
            }
        )
        examples = [
            {
                "image": [np.zeros((8, 8, 3), dtype=np.uint8)],
                "lang": "pick",
                "action": np.ones((4, 3), dtype=np.float32),
                "fixed_horizon_latent": np.ones((8,), dtype=np.float32),
            }
        ]

        with (
            mock.patch.object(qsg, "get_vlm_model", return_value=_FakeVLMInterface()),
            mock.patch.object(qsg, "get_action_model", return_value=_FakeActionHead()),
            mock.patch.object(qsg.torch, "autocast", lambda *args, **kwargs: contextlib.nullcontext()),
        ):
            model = qsg.Qwen_Stage_GR00T(config=cfg)
            out = model.forward(examples)

        self.assertIn("stage_loss", out)
        self.assertEqual(out["stage_target_mode_id"].item(), 1.0)

    def test_predict_action_exposes_online_stage_tracker_outputs(self):
        try:
            from omegaconf import OmegaConf
            import starVLA.model.framework.VLM4A.QwenStageGR00T as qsg
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional project dependency not installed: {exc.name}")

        cfg = OmegaConf.create(
            {
                "framework": {
                    "name": "QwenStageGR00T",
                    "qwenvl": {"base_vlm": "mock-qwen", "attn_implementation": "eager", "vl_hidden_dim": 8},
                    "action_model": {
                        "action_model_type": "DiT-B",
                        "action_dim": 3,
                        "state_dim": 0,
                        "action_horizon": 4,
                        "repeated_diffusion_steps": 1,
                        "diffusion_model_cfg": {"cross_attention_dim": 8},
                    },
                    "stage_world_model": {
                        "num_stages": 4,
                        "hidden_dim": 16,
                        "num_stage_tokens": 1,
                        "action_conditioning": True,
                        "use_stage_tracker": True,
                    },
                    "stage_flow_optimization": {"enabled": False},
                },
                "datasets": {"vla_data": {}},
                "trainer": {"learning_rate": {"base": 1e-4}},
            }
        )
        examples = [
            {
                "image": [np.zeros((8, 8, 3), dtype=np.uint8)],
                "lang": "pick",
            },
            {
                "image": [np.zeros((8, 8, 3), dtype=np.uint8)],
                "lang": "place",
            },
        ]

        with (
            mock.patch.object(qsg, "get_vlm_model", return_value=_FakeVLMInterface()),
            mock.patch.object(qsg, "get_action_model", return_value=_FakeActionHead()),
            mock.patch.object(qsg, "to_pil_preserve", lambda image: image),
            mock.patch.object(qsg.torch, "autocast", lambda *args, **kwargs: contextlib.nullcontext()),
        ):
            model = qsg.Qwen_Stage_GR00T(config=cfg)
            out = model.predict_action(examples, num_ddim_steps=7)

        self.assertEqual(out["normalized_actions"].shape, (2, 4, 3))
        self.assertEqual(out["stage_goal_latent"].shape, (2, 8))
        self.assertEqual(out["predicted_stage_id"].shape, (2,))
        self.assertEqual(out["predicted_stage_logits"].shape, (2, 4))
        self.assertEqual(model.action_model.last_num_inference_timesteps, 7)


if __name__ == "__main__":
    unittest.main()
