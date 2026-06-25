import unittest

import torch

from starVLA.training.trainer_utils.metrics import collect_scalar_metrics


class StageTrainingMetricsTest(unittest.TestCase):
    def test_collects_stage_scalar_metrics_from_framework_output(self):
        output = {
            "action_loss": torch.tensor(3.0),
            "raw_action_loss": torch.tensor(2.0),
            "stage_loss": torch.tensor(0.5),
            "stage_tracker_loss": torch.tensor(0.25),
            "stage_progress_reward": torch.tensor(-0.1),
            "stage_flow_weight_mean": torch.tensor(1.25),
            "stage_flow_weight_min": torch.tensor(0.5),
            "stage_flow_weight_max": torch.tensor(2.0),
            "stage_flow_weight_std": torch.tensor(0.75),
            "stage_proximal_loss": torch.tensor(0.05),
            "stage_id_mean": torch.tensor(2.0),
            "stage_target_mode_id": torch.tensor(1.0),
        }

        metrics = collect_scalar_metrics(output)

        self.assertNotIn("action_loss", metrics)
        for key in (
            "raw_action_loss",
            "stage_loss",
            "stage_tracker_loss",
            "stage_progress_reward",
            "stage_flow_weight_mean",
            "stage_flow_weight_min",
            "stage_flow_weight_max",
            "stage_flow_weight_std",
            "stage_proximal_loss",
            "stage_id_mean",
            "stage_target_mode_id",
        ):
            self.assertIn(key, metrics)
            self.assertIsInstance(metrics[key], float)

    def test_skips_non_scalar_and_non_tensor_values(self):
        metrics = collect_scalar_metrics(
            {
                "action_loss": torch.tensor(1.0),
                "stage_loss": torch.tensor([1.0, 2.0]),
                "stage_name": "grasp",
                "stage_id_mean": torch.tensor(3.0),
            }
        )

        self.assertEqual(metrics, {"stage_id_mean": 3.0})


if __name__ == "__main__":
    unittest.main()
