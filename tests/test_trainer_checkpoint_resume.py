import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from starVLA.training.train_starvla import VLATrainer


class TrainerCheckpointResumeTest(unittest.TestCase):
    def test_companion_path_matches_both_checkpoint_formats(self):
        self.assertEqual(
            VLATrainer._trainer_state_path("steps_5000_pytorch_model.pt"),
            "steps_5000_trainer_state.pt",
        )
        self.assertEqual(
            VLATrainer._trainer_state_path("steps_5000_model.safetensors"),
            "steps_5000_trainer_state.pt",
        )

    def test_restores_optimizer_and_scheduler_without_replaying_steps(self):
        source_param = torch.nn.Parameter(torch.tensor([1.0]))
        source_optimizer = torch.optim.AdamW([source_param], lr=0.01)
        source_scheduler = torch.optim.lr_scheduler.LambdaLR(
            source_optimizer, lr_lambda=lambda step: 1.0 / (step + 1)
        )
        source_optimizer.zero_grad()
        source_param.grad = torch.tensor([2.0])
        source_optimizer.step()
        source_scheduler.step()

        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "steps_1_trainer_state.pt"
            torch.save(
                {
                    "completed_steps": 1,
                    "optimizer": source_optimizer.state_dict(),
                    "lr_scheduler": source_scheduler.state_dict(),
                },
                state_path,
            )

            target_param = torch.nn.Parameter(torch.tensor([1.0]))
            trainer = VLATrainer.__new__(VLATrainer)
            trainer.optimizer = torch.optim.AdamW([target_param], lr=0.01)
            trainer.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                trainer.optimizer, lr_lambda=lambda step: 1.0 / (step + 1)
            )
            trainer.completed_steps = 1
            trainer.resume_trainer_state_path = str(state_path)
            trainer._restored_trainer_state = False

            with mock.patch("starVLA.training.train_starvla.logger"):
                trainer._restore_trainer_state()

        self.assertTrue(trainer._restored_trainer_state)
        self.assertEqual(trainer.lr_scheduler.last_epoch, source_scheduler.last_epoch)
        self.assertTrue(trainer.optimizer.state)


if __name__ == "__main__":
    unittest.main()
