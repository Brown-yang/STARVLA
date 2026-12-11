import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from starVLA.training.train_starvla import VLATrainer
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils


class _TinyFramework(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.action_model = torch.nn.Linear(3, 2)
        self.stage_tracker = torch.nn.Linear(3, 4)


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

    def test_latest_checkpoint_skips_model_without_trainer_state(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "steps_5000_pytorch_model.pt").write_bytes(b"complete model")
            (root / "steps_5000_trainer_state.pt").write_bytes(b"complete state")
            (root / "steps_10000_pytorch_model.pt").write_bytes(b"partial latest model")

            trainer = VLATrainer.__new__(VLATrainer)
            trainer.accelerator = mock.Mock()
            checkpoint, steps = trainer._get_latest_checkpoint(str(root))

        self.assertEqual(Path(checkpoint).name, "steps_5000_pytorch_model.pt")
        self.assertEqual(steps, 5000)
        self.assertTrue(any("Skipping incomplete checkpoint" in str(call) for call in trainer.accelerator.print.call_args_list))

    def test_partial_bc_load_is_exact_and_does_not_touch_new_stage_modules(self):
        source = _TinyFramework()
        target = _TinyFramework()
        with torch.no_grad():
            source.action_model.weight.fill_(2.5)
            source.action_model.bias.fill_(-0.75)
            target.stage_tracker.weight.fill_(7.0)
            target.stage_tracker.bias.fill_(8.0)
        tracker_before = {key: value.clone() for key, value in target.stage_tracker.state_dict().items()}

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "bc.pt"
            torch.save(source.state_dict(), checkpoint)
            TrainerUtils.load_pretrained_backbones(target, str(checkpoint), "action_model")

        for key, value in source.action_model.state_dict().items():
            self.assertTrue(torch.equal(value, target.action_model.state_dict()[key]))
        for key, value in tracker_before.items():
            self.assertTrue(torch.equal(value, target.stage_tracker.state_dict()[key]))

    def test_partial_bc_load_fails_if_action_head_is_absent(self):
        target = _TinyFramework()
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / "bad_bc.pt"
            torch.save({"stage_tracker.weight": target.stage_tracker.weight}, checkpoint)
            with self.assertRaisesRegex(KeyError, "requested module 'action_model'"):
                TrainerUtils.load_pretrained_backbones(target, str(checkpoint), "action_model")


if __name__ == "__main__":
    unittest.main()
