import unittest

import numpy as np

from deployment.model_server.policy_wrapper import PolicyServerWrapper


class _Framework:
    def predict_action(self, examples, **kwargs):
        batch = len(examples)
        return {
            "normalized_actions": np.zeros((batch, 2, 3), dtype=np.float32),
            "predicted_stage_id": np.arange(batch, dtype=np.int64),
            "predicted_stage_logits": np.ones((batch, 4), dtype=np.float32),
            "stage_goal_latent": np.ones((batch, 8), dtype=np.float32),
        }


class _Processor:
    def unapply_actions(self, actions):
        return actions + 2.0


class StagePolicyWrapperTest(unittest.TestCase):
    def test_policy_server_exposes_cpu_device_override(self):
        from deployment.model_server.server_policy import build_argparser

        args = build_argparser().parse_args(["--ckpt_path", "demo.pt", "--device", "cpu"])
        self.assertEqual(args.device, "cpu")

    def test_preserves_stage_rollout_diagnostics(self):
        wrapper = PolicyServerWrapper.__new__(PolicyServerWrapper)
        wrapper._framework = _Framework()
        wrapper._default_unnorm_key = "robot"
        wrapper._available_unnorm_keys = ["robot"]
        wrapper._get_processor = lambda _: _Processor()

        out = wrapper.predict_action([{"image": [], "lang": "a"}, {"image": [], "lang": "b"}])

        self.assertTrue(np.all(out["actions"] == 2.0))
        self.assertEqual(out["predicted_stage_id"].shape, (2,))
        self.assertEqual(out["predicted_stage_logits"].shape, (2, 4))
        self.assertEqual(out["stage_goal_latent"].shape, (2, 8))


if __name__ == "__main__":
    unittest.main()
