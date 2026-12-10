"""Contact-rich RLBench LeRobot-v3 datasets used by the idea experiments."""

from starVLA.dataloader.gr00t_lerobot.datasets import ModalityConfig
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag
from starVLA.dataloader.gr00t_lerobot.transform.base import ComposedModalityTransform
from starVLA.dataloader.gr00t_lerobot.transform.state_action import (
    StateActionToTensor,
    StateActionTransform,
)


class RLBenchPandaEEDataConfig:
    """Absolute end-effector pose plus gripper for the RLBench Panda."""

    embodiment_tag = EmbodimentTag.FRANKA
    video_keys = ["video.front", "video.wrist"]
    state_keys = ["state.position", "state.rotation", "state.gripper"]
    action_keys = ["action.position", "action.rotation", "action.gripper"]
    action_key_dims = {"action.position": 3, "action.rotation": 4, "action.gripper": 1}
    state_key_dims = {"state.position": 3, "state.rotation": 4, "state.gripper": 1}
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(8))
    state_indices = [0]

    def modality_config(self):
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.state_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self):
        return ComposedModalityTransform(
            transforms=[
                StateActionToTensor(apply_to=self.action_keys),
                StateActionTransform(
                    apply_to=self.action_keys,
                    normalization_modes={key: "min_max" for key in self.action_keys},
                ),
            ]
        )


ROBOT_TYPE_CONFIG_MAP = {
    "rlbench_panda_ee": RLBenchPandaEEDataConfig(),
}

DATASET_NAMED_MIXTURES = {
    "rlbench_pick_and_lift": [
        ("rlbench_pick_and_lift", 1.0, "rlbench_panda_ee"),
    ],
    "rlbench_plug_charger": [
        ("rlbench_plug_charger_in_power_supply", 1.0, "rlbench_panda_ee"),
    ],
    "rlbench_stack_blocks": [
        ("rlbench_stack_blocks", 1.0, "rlbench_panda_ee"),
    ],
    "rlbench_contact_rich": [
        ("rlbench_pick_and_lift", 1.0, "rlbench_panda_ee"),
        ("rlbench_plug_charger_in_power_supply", 1.0, "rlbench_panda_ee"),
        ("rlbench_stack_blocks", 1.0, "rlbench_panda_ee"),
    ],
}
