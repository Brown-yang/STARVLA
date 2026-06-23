import unittest

import torch

from starVLA.model.modules.action_model.flow_losses import stage_guided_flow_loss


class GR00TFlowSPFTest(unittest.TestCase):
    def test_sample_weight_and_proximal_loss_enter_flow_objective(self):
        pred_velocity = torch.zeros(2, 2, 1)
        target_velocity = torch.tensor([[[-1.0], [-1.0]], [[-2.0], [-2.0]]])
        reference_velocity = torch.zeros_like(pred_velocity) + 0.5

        out = stage_guided_flow_loss(
            pred_velocity=pred_velocity,
            target_velocity=target_velocity,
            sample_weight=torch.tensor([1.0, 3.0]),
            reference_velocity=reference_velocity,
            proximal_weight=2.0,
        )

        self.assertAlmostEqual(out["flow_loss"].item(), 6.5, places=5)
        self.assertAlmostEqual(out["proximal_loss"].item(), 0.25, places=5)
        self.assertAlmostEqual(out["loss"].item(), 7.0, places=5)
        self.assertTrue(torch.equal(out["per_sample_flow_loss"], torch.tensor([1.0, 4.0])))

    def test_sample_weight_batch_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, "sample_weight must have batch size"):
            stage_guided_flow_loss(
                pred_velocity=torch.zeros(2, 2, 1),
                target_velocity=torch.ones(2, 2, 1),
                sample_weight=torch.tensor([1.0]),
            )

    def test_unweighted_loss_remains_standard_flow_matching(self):
        out = stage_guided_flow_loss(
            pred_velocity=torch.zeros(2, 2, 1),
            target_velocity=torch.tensor([[[1.0], [1.0]], [[3.0], [3.0]]]),
        )

        self.assertAlmostEqual(out["flow_loss"].item(), 5.0, places=5)
        self.assertAlmostEqual(out["loss"].item(), 5.0, places=5)
        self.assertNotIn("proximal_loss", out)


if __name__ == "__main__":
    unittest.main()
