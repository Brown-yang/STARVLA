# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""Qwen Stage-GR00T framework.

This is the first project-level landing of the idea in
``current_idea_stage_normalized_vla.md``.  It keeps the Qwen VLM backbone
unchanged, predicts a current-stage completion target from pooled VLM latents,
and routes the predicted stage-goal tokens to the flow action head as
action-side cross-attention context.
"""

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.distributed as dist

from deployment.model_server.tools.image_tools import to_pil_preserve
from starVLA.model.framework.base_framework import baseframework
from starVLA.model.framework.share_tools import merge_framework_config
from starVLA.model.framework.VLM4A.QwenGR00T import QwenGR00TDefaultConfig
from starVLA.model.modules.action_model.GR00T_ActionHeader import FlowmatchingActionHead, get_action_model
from starVLA.model.modules.vlm import get_vlm_model
from starVLA.model.modules.world_model.stage_normalized import StageNormalizedWorldModel
from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.training.trainer_utils import initialize_overwatch
from starVLA.training.trainer_utils.latent_artifacts import append_latent_transition_rows
from starVLA.training.trainer_utils.trainer_tools import resize_images

logger = initialize_overwatch(__name__)


@dataclass
class QwenStageGR00TDefaultConfig(QwenGR00TDefaultConfig):
    """Defaults for the stage-normalized Qwen GR00T variant."""

    name: str = "QwenStageGR00T"
    stage_world_model: dict = field(
        default_factory=lambda: {
            "enabled": True,
            "num_stages": 16,
            "hidden_dim": 1024,
            "num_stage_tokens": 1,
            "action_conditioning": True,
            "loss_weight": 0.1,
            "dynamics_loss_weight": 0.1,
            "stage_tracker_loss_weight": 0.05,
            "reward_alpha": 0.1,
            "use_stage_tracker": True,
            "stage_teacher_forcing_ratio": 0.9,
            "tracker_history_length": 2,
            "history_image_key": "stage_history_image",
            "target_mode": "stage_completion",
            "condition_mode": "stage_goal",
            "use_stage_condition": True,
            # Supported example keys:
            #   stage_id: int semantic stage id
            #   stage_goal_latent / stage_end_latent / stage_target_latent: [D]
            #   stage_end_image: image(s) at the current stage boundary
            #   fixed_horizon_latent / fixed_horizon_image: fixed-H baseline target
            "stage_id_key": "stage_id",
            "goal_latent_keys": ["stage_goal_latent", "stage_end_latent", "stage_target_latent"],
            "stage_end_image_key": "stage_end_image",
            "fixed_horizon_latent_key": "fixed_horizon_latent",
            "fixed_horizon_image_key": "fixed_horizon_image",
            "latent_artifact_path": None,
            "latent_artifact_vector": "target_delta",
            # Diagnostic exports are deliberately sparse and bounded.  Writing
            # every batch for a 100k-step run creates an unnecessarily large
            # artifact and over-represents adjacent optimizer steps.
            "latent_artifact_interval": 1000,
            "latent_artifact_max_rows": 512,
        }
    )
    stage_flow_optimization: dict = field(
        default_factory=lambda: {
            "enabled": False,
            "reward_weighting": True,
            "beta": 1.0,
            "weight_min": 0.25,
            "weight_max": 4.0,
            "reward_warmup_steps": 0,
            "proximal_weight": 0.0,
            "use_reference_action_head": True,
            "require_pretrained_reference": True,
        }
    )


@FRAMEWORK_REGISTRY.register("QwenStageGR00T")
class Qwen_Stage_GR00T(baseframework):
    """QwenGR00T with stage-normalized latent world modeling."""

    def __init__(
        self,
        config: Optional[dict] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.config = merge_framework_config(QwenStageGR00TDefaultConfig, config)
        self.qwen_vl_interface = get_vlm_model(config=self.config)

        hidden_size = int(self.qwen_vl_interface.model.config.hidden_size)
        self.config.framework.action_model.diffusion_model_cfg.cross_attention_dim = hidden_size
        self.action_model: FlowmatchingActionHead = get_action_model(config=self.config)
        self.action_horizon = int(self.config.framework.action_model.action_horizon)

        swm_cfg = self.config.framework.stage_world_model
        self.stage_loss_weight = float(swm_cfg.get("loss_weight", 0.1))
        self.stage_tracker_loss_weight = float(swm_cfg.get("stage_tracker_loss_weight", 0.05))
        self.dynamics_loss_weight = float(swm_cfg.get("dynamics_loss_weight", 0.1))
        self.stage_target_mode = str(swm_cfg.get("target_mode", "stage_completion"))
        self.stage_world_model = StageNormalizedWorldModel(
            latent_dim=hidden_size,
            action_dim=int(self.config.framework.action_model.action_dim),
            action_horizon=self.action_horizon,
            num_stages=int(swm_cfg.get("num_stages", 16)),
            hidden_dim=int(swm_cfg.get("hidden_dim", hidden_size)),
            num_stage_tokens=int(swm_cfg.get("num_stage_tokens", 1)),
            action_conditioning=bool(swm_cfg.get("action_conditioning", True)),
            reward_alpha=float(swm_cfg.get("reward_alpha", 0.1)),
            use_stage_tracker=bool(swm_cfg.get("use_stage_tracker", True)),
            stage_teacher_forcing_ratio=float(swm_cfg.get("stage_teacher_forcing_ratio", 0.9)),
            condition_mode=str(swm_cfg.get("condition_mode", "stage_goal")),
            use_stage_condition=bool(swm_cfg.get("use_stage_condition", True)),
        )
        self.stage_flow_cfg = self.config.framework.stage_flow_optimization
        self.training_step = 0
        self._latent_artifact_rows = None
        if self.stage_flow_cfg.get("enabled", False):
            target_cfg = self.config.datasets.vla_data.get("fixed_horizon_target", {})
            dynamics_horizon = int(target_cfg.get("horizon", self.action_horizon))
            if dynamics_horizon != self.action_horizon:
                raise ValueError(
                    "SPF dynamics target horizon must equal action_horizon; "
                    f"got {dynamics_horizon} vs {self.action_horizon}."
                )
        self.action_model_ref = None
        self._reference_initialized_from_pretrained = False
        if self.stage_flow_cfg.get("enabled", False) and self.stage_flow_cfg.get("use_reference_action_head", True):
            self.action_model_ref = copy.deepcopy(self.action_model)
            self.action_model_ref.eval()
            for param in self.action_model_ref.parameters():
                param.requires_grad_(False)

    def initialize_reference_policy(self, *, from_pretrained: bool = False) -> None:
        """Freeze a snapshot of the currently loaded imitation action policy."""
        if not self.stage_flow_cfg.get("enabled", False) or not self.stage_flow_cfg.get(
            "use_reference_action_head", True
        ):
            return
        self.action_model_ref = copy.deepcopy(self.action_model).eval()
        for param in self.action_model_ref.parameters():
            param.requires_grad_(False)
        self._reference_initialized_from_pretrained = bool(from_pretrained)

    def mark_reference_policy_restored(self) -> None:
        """Record that a full checkpoint restored the frozen BC reference."""
        if self.action_model_ref is not None:
            self._reference_initialized_from_pretrained = True

    def set_training_step(self, step: int) -> None:
        self.training_step = int(step)

    def _pool_backbone_latent(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        """Mean-pool VLM hidden states into a compact latent ``z_t``."""

        if attention_mask is None:
            return hidden_states.mean(dim=1)

        mask = attention_mask.to(device=hidden_states.device, dtype=hidden_states.dtype).unsqueeze(-1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        return (hidden_states * mask).sum(dim=1) / denom

    def _stage_ids_from_examples(self, examples: List[dict], device: torch.device) -> torch.Tensor | None:
        key = self.config.framework.stage_world_model.get("stage_id_key", "stage_id")
        if not any(key in example for example in examples):
            return None
        ids = [int(example.get(key, 0)) for example in examples]
        return torch.tensor(ids, device=device, dtype=torch.long)

    def _stage_supervision_mask(self, examples: List[dict], device: torch.device) -> torch.Tensor | None:
        if not any("stage_supervision_valid" in example for example in examples):
            return None
        return torch.tensor(
            [bool(example.get("stage_supervision_valid", False)) for example in examples],
            device=device,
            dtype=torch.bool,
        )

    def _stage_supervision_weights(self, examples: List[dict], device: torch.device) -> torch.Tensor | None:
        if not any("stage_confidence" in example for example in examples):
            return None
        return torch.tensor(
            [float(example.get("stage_confidence", 0.0)) for example in examples],
            device=device,
            dtype=torch.float32,
        )

    def _stage_history_latents(
        self,
        examples: List[dict],
        current_latent: torch.Tensor,
    ) -> torch.Tensor:
        """Encode past observations and append the current latent for g_phi(z_{t-m:t}, l)."""
        swm_cfg = self.config.framework.stage_world_model
        key = swm_cfg.get("history_image_key", "stage_history_image")
        max_history = int(swm_cfg.get("tracker_history_length", 0))
        if max_history <= 0 or not all(example.get(key) for example in examples):
            return current_latent.unsqueeze(1)

        histories = [list(example[key])[-max_history:] for example in examples]
        history_length = min(len(history) for history in histories)
        if history_length <= 0:
            return current_latent.unsqueeze(1)
        histories = [history[-history_length:] for history in histories]

        flat_images = []
        flat_instructions = []
        for example, history in zip(examples, histories):
            for timestep_images in history:
                flat_images.append(to_pil_preserve(timestep_images))
                flat_instructions.append(example["lang"])

        history_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            images=flat_images,
            instructions=flat_instructions,
        )
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            history_outputs = self.qwen_vl_interface(
                **history_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            history_hidden = history_outputs.hidden_states[-1]
            history_latent = self._pool_backbone_latent(
                history_hidden, history_inputs.get("attention_mask", None)
            )
        history_latent = history_latent.view(len(examples), history_length, -1)
        history_latent = history_latent.to(device=current_latent.device, dtype=current_latent.dtype).detach()
        return torch.cat([history_latent, current_latent.unsqueeze(1)], dim=1)

    def _latent_target_from_examples(
        self,
        examples: List[dict],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Read precomputed stage-goal latents if the dataloader provides them."""

        keys = list(self.config.framework.stage_world_model.get("goal_latent_keys", []))
        values = []
        for example in examples:
            value = None
            for key in keys:
                if key in example:
                    value = example[key]
                    break
            if value is None:
                return None
            values.append(value)
        return torch.as_tensor(np.asarray(values), device=device, dtype=dtype)

    def _image_target_from_examples(
        self,
        examples: List[dict],
        device: torch.device,
        dtype: torch.dtype,
        image_key: str = None,
    ) -> torch.Tensor | None:
        """Encode stage-boundary images into target latents when provided."""

        image_key = image_key or self.config.framework.stage_world_model.get("stage_end_image_key", "stage_end_image")
        if not examples or not all(image_key in example for example in examples):
            return None

        stage_images = [to_pil_preserve(example[image_key]) for example in examples]
        instructions = [example["lang"] for example in examples]
        target_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=stage_images, instructions=instructions)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            target_outputs = self.qwen_vl_interface(
                **target_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            target_hidden = target_outputs.hidden_states[-1]
            target_mask = target_inputs.get("attention_mask", None)
            target_latent = self._pool_backbone_latent(target_hidden, target_mask)
        return target_latent.to(device=device, dtype=dtype).detach()

    def _target_goal_latent(
        self,
        examples: List[dict],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if self.stage_target_mode == "fixed_horizon":
            swm_cfg = self.config.framework.stage_world_model
            latent_key = swm_cfg.get("fixed_horizon_latent_key", "fixed_horizon_latent")
            if all(latent_key in example for example in examples):
                values = [example[latent_key] for example in examples]
                return torch.as_tensor(np.asarray(values), device=device, dtype=dtype)
            image_key = swm_cfg.get("fixed_horizon_image_key", "fixed_horizon_image")
            return self._image_target_from_examples(examples, device=device, dtype=dtype, image_key=image_key)

        target = self._latent_target_from_examples(examples, device=device, dtype=dtype)
        if target is not None:
            return target
        return self._image_target_from_examples(examples, device=device, dtype=dtype)

    def _action_target_latent(
        self, examples: List[dict], device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor | None:
        swm_cfg = self.config.framework.stage_world_model
        latent_key = swm_cfg.get("fixed_horizon_latent_key", "fixed_horizon_latent")
        if all(latent_key in example for example in examples):
            values = [example[latent_key] for example in examples]
            return torch.as_tensor(np.asarray(values), device=device, dtype=dtype)
        image_key = swm_cfg.get("fixed_horizon_image_key", "fixed_horizon_image")
        return self._image_target_from_examples(examples, device=device, dtype=dtype, image_key=image_key)

    def _target_mode_id(self) -> int:
        return 1 if self.stage_target_mode == "fixed_horizon" else 0

    def _stage_names_from_examples(self, examples: List[dict], stage_ids: torch.Tensor) -> list[str]:
        names = []
        for idx, example in enumerate(examples):
            fallback = int(stage_ids[idx].detach().cpu().item())
            names.append(str(example.get("stage_name", fallback)))
        return names

    def _maybe_export_latent_artifact(self, examples: List[dict], stage_output) -> None:
        swm_cfg = self.config.framework.stage_world_model
        output_path = swm_cfg.get("latent_artifact_path", None)
        if not output_path:
            return
        if dist.is_initialized() and dist.get_rank() != 0:
            return

        interval = int(swm_cfg.get("latent_artifact_interval", 1000))
        max_rows = int(swm_cfg.get("latent_artifact_max_rows", 512))
        if interval <= 0:
            raise ValueError("latent_artifact_interval must be positive")
        if max_rows <= 0 or self.training_step % interval != 0:
            return

        # Count an existing artifact on first use so resumed jobs retain the
        # same hard cap instead of appending another full sample.
        if self._latent_artifact_rows is None:
            artifact_path = Path(output_path)
            if artifact_path.exists():
                with artifact_path.open("r", errors="ignore") as artifact_file:
                    self._latent_artifact_rows = max(sum(1 for _ in artifact_file) - 1, 0)
            else:
                self._latent_artifact_rows = 0
        remaining = max_rows - self._latent_artifact_rows
        if remaining <= 0:
            return

        vector_name = swm_cfg.get("latent_artifact_vector", "target_delta")
        vectors = getattr(stage_output, vector_name, None)
        if vectors is None:
            return
        vectors = vectors[:remaining]
        selected_examples = examples[: vectors.shape[0]]

        append_latent_transition_rows(
            output_path=output_path,
            vectors=vectors,
            stage_names=self._stage_names_from_examples(
                selected_examples, stage_output.stage_ids[: vectors.shape[0]]
            ),
            experiment=getattr(self.config, "run_id", ""),
            seed=getattr(self.config, "seed", ""),
            checkpoint=getattr(self.config.trainer, "pretrained_checkpoint", "")
            if hasattr(self.config, "trainer")
            else "",
            config=getattr(self.config, "config_yaml", ""),
            target_type=self.stage_target_mode,
        )
        self._latent_artifact_rows += int(vectors.shape[0])

    def _append_stage_tokens(
        self,
        last_hidden: torch.Tensor,
        attention_mask: torch.Tensor | None,
        stage_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Append stage-goal tokens to the action-side cross-attention context."""

        conditioned_hidden = torch.cat([last_hidden, stage_tokens.to(dtype=last_hidden.dtype)], dim=1)
        if attention_mask is None:
            return conditioned_hidden, None

        stage_mask = torch.ones(
            attention_mask.shape[0],
            stage_tokens.shape[1],
            device=attention_mask.device,
            dtype=attention_mask.dtype,
        )
        conditioned_mask = torch.cat([attention_mask, stage_mask], dim=1).to(dtype=torch.bool)
        return conditioned_hidden, conditioned_mask

    def _stage_flow_weights(self, progress_reward: torch.Tensor | None) -> torch.Tensor | None:
        if not self.stage_flow_cfg.get("enabled", False) or not self.stage_flow_cfg.get("reward_weighting", True):
            return None
        if progress_reward is None:
            return None
        if self.training_step < int(self.stage_flow_cfg.get("reward_warmup_steps", 0)):
            return None

        reward = progress_reward.detach().float()
        if dist.is_initialized():
            moments = torch.stack(
                [reward.sum(), reward.square().sum(), reward.new_tensor(float(reward.numel()))]
            )
            dist.all_reduce(moments, op=dist.ReduceOp.SUM)
            global_count = moments[2].clamp_min(1.0)
            global_mean = moments[0] / global_count
            global_variance = (moments[1] / global_count - global_mean.square()).clamp_min(0.0)
            normalized = (reward - global_mean) / global_variance.sqrt().clamp_min(1e-6)
        elif reward.numel() <= 1:
            normalized = reward - reward.mean()
        else:
            normalized = (reward - reward.mean()) / reward.std(unbiased=False).clamp_min(1e-6)
        beta = float(self.stage_flow_cfg.get("beta", 1.0))
        weights = torch.exp(beta * normalized)
        weights = weights.clamp(
            min=float(self.stage_flow_cfg.get("weight_min", 0.25)),
            max=float(self.stage_flow_cfg.get("weight_max", 4.0)),
        )
        return weights.to(dtype=progress_reward.dtype, device=progress_reward.device)

    def _stage_world_output(
        self,
        examples: List[dict],
        last_hidden: torch.Tensor,
        actions: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
    ):
        current_latent = self._pool_backbone_latent(last_hidden, attention_mask)
        stage_ids = self._stage_ids_from_examples(examples, current_latent.device)
        target_goal_latent = self._target_goal_latent(examples, current_latent.device, current_latent.dtype)
        if self.stage_target_mode == "fixed_horizon":
            action_target_latent = target_goal_latent
        else:
            action_target_latent = self._action_target_latent(examples, current_latent.device, current_latent.dtype)
        supervision_mask = self._stage_supervision_mask(examples, current_latent.device)
        supervision_weights = self._stage_supervision_weights(examples, current_latent.device)
        stage_history_latents = self._stage_history_latents(examples, current_latent)
        world_dtype = next(self.stage_world_model.parameters()).dtype
        return self.stage_world_model(
            current_latent=current_latent.to(dtype=world_dtype),
            actions=actions.to(dtype=world_dtype) if actions is not None else None,
            stage_ids=stage_ids,
            target_goal_latent=(
                target_goal_latent.to(dtype=world_dtype) if target_goal_latent is not None else None
            ),
            action_target_latent=(
                action_target_latent.to(dtype=world_dtype) if action_target_latent is not None else None
            ),
            supervision_mask=supervision_mask,
            stage_history_latents=stage_history_latents.to(dtype=world_dtype),
            supervision_weights=supervision_weights,
        )

    def forward(self, examples: List[dict] = None, **kwargs) -> dict:
        batch_images = [example["image"] for example in examples]
        instructions = [example["lang"] for example in examples]
        actions = [example["action"] for example in examples]
        state = [example["state"] for example in examples] if "state" in examples[0] else None

        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        backbone_attention_mask = qwen_inputs.get("attention_mask", None)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = qwenvl_outputs.hidden_states[-1]

        with torch.autocast("cuda", dtype=torch.float32):
            actions = torch.tensor(np.array(actions), device=last_hidden.device, dtype=last_hidden.dtype)
            actions_target = actions[:, -self.action_horizon :, :]

            stage_output = self._stage_world_output(
                examples=examples,
                last_hidden=last_hidden,
                actions=actions_target,
                attention_mask=backbone_attention_mask,
            )
            self._maybe_export_latent_artifact(examples, stage_output)
            conditioned_hidden, conditioned_mask = self._append_stage_tokens(
                last_hidden,
                backbone_attention_mask,
                stage_output.stage_tokens,
            )

            repeated_diffusion_steps = self.config.framework.action_model.get("repeated_diffusion_steps", 4)
            action_dtype = next(self.action_model.parameters()).dtype
            actions_target_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1).to(
                dtype=action_dtype
            )
            conditioned_hidden = conditioned_hidden.repeat(repeated_diffusion_steps, 1, 1).to(
                dtype=action_dtype
            )
            reference_hidden = last_hidden.repeat(repeated_diffusion_steps, 1, 1).to(dtype=action_dtype)
            sample_weight = self._stage_flow_weights(stage_output.progress_reward)
            if self.stage_flow_cfg.get("enabled", False) and stage_output.dynamics_loss is None:
                raise RuntimeError(
                    "Stage-guided flow requires an action-conditioned dynamics target. "
                    "Set datasets.vla_data.fixed_horizon_target.include_target_image=true."
                )
            if sample_weight is not None:
                sample_weight = sample_weight.repeat(repeated_diffusion_steps)
            if conditioned_mask is not None:
                conditioned_mask = conditioned_mask.repeat(repeated_diffusion_steps, 1).to(dtype=torch.bool)
            reference_mask = None
            if backbone_attention_mask is not None:
                reference_mask = backbone_attention_mask.repeat(repeated_diffusion_steps, 1).to(dtype=torch.bool)

            state_repeated = None
            if state is not None:
                state = torch.tensor(np.array(state), device=last_hidden.device, dtype=last_hidden.dtype)
                state_repeated = state.repeat(repeated_diffusion_steps, 1, 1).to(dtype=action_dtype)

            if self.action_model_ref is not None:
                self.action_model_ref.eval()
            action_out = self.action_model(
                conditioned_hidden,
                actions_target_repeated,
                state_repeated,
                encoder_attention_mask=conditioned_mask,
                sample_weight=sample_weight,
                reference_model=self.action_model_ref,
                reference_vl_embs=reference_hidden,
                reference_encoder_attention_mask=reference_mask,
                proximal_weight=float(self.stage_flow_cfg.get("proximal_weight", 0.0)),
                return_details=True,
            )
            raw_action_loss = action_out["per_sample_flow_loss"].mean()
            stage_loss = stage_output.stage_loss
            action_loss = action_out["loss"]
            if stage_loss is not None:
                action_loss = action_loss + self.stage_loss_weight * stage_loss
            if stage_output.stage_tracker_loss is not None:
                action_loss = action_loss + self.stage_tracker_loss_weight * stage_output.stage_tracker_loss
            if stage_output.dynamics_loss is not None:
                action_loss = action_loss + self.dynamics_loss_weight * stage_output.dynamics_loss

        out = {
            "action_loss": action_loss,
            "raw_action_loss": raw_action_loss.detach(),
            "stage_weighted_flow_loss": action_out["flow_loss"].detach(),
        }
        if "proximal_loss" in action_out:
            out["stage_proximal_loss"] = action_out["proximal_loss"].detach()
        if sample_weight is not None:
            detached_weight = sample_weight.detach().float()
            out["stage_flow_weight_mean"] = detached_weight.mean()
            out["stage_flow_weight_min"] = detached_weight.min()
            out["stage_flow_weight_max"] = detached_weight.max()
            out["stage_flow_weight_std"] = detached_weight.std(unbiased=False)
        if self.stage_flow_cfg.get("enabled", False):
            out["stage_flow_active"] = torch.tensor(float(sample_weight is not None), device=action_loss.device)
        if stage_loss is not None:
            out["stage_loss"] = stage_loss.detach()
        if stage_output.stage_tracker_loss is not None:
            out["stage_tracker_loss"] = stage_output.stage_tracker_loss.detach()
        if stage_output.dynamics_loss is not None:
            out["stage_dynamics_loss"] = stage_output.dynamics_loss.detach()
        out["stage_id_mean"] = stage_output.stage_ids.detach().float().mean()
        if stage_output.progress_reward is not None:
            out["stage_progress_reward"] = stage_output.progress_reward.detach().mean()
        out["stage_target_mode_id"] = torch.tensor(float(self._target_mode_id()), device=action_loss.device)
        return out

    @torch.inference_mode()
    def predict_action(self, examples: List[dict], **kwargs) -> dict:
        if type(examples) is not list:
            examples = [examples]
        batch_images = [to_pil_preserve(example["image"]) for example in examples]
        instructions = [example["lang"] for example in examples]
        state = [example["state"] for example in examples] if "state" in examples[0] else None

        train_obs_image_size = getattr(self.config.datasets.vla_data, "obs_image_size", None)
        if train_obs_image_size:
            batch_images = resize_images(batch_images, target_size=train_obs_image_size)

        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        backbone_attention_mask = qwen_inputs.get("attention_mask", None)
        if backbone_attention_mask is not None:
            backbone_attention_mask = backbone_attention_mask.to(dtype=torch.bool)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = qwenvl_outputs.hidden_states[-1]

        stage_output = self._stage_world_output(
            examples=examples,
            last_hidden=last_hidden,
            actions=None,
            attention_mask=backbone_attention_mask,
        )
        conditioned_hidden, conditioned_mask = self._append_stage_tokens(
            last_hidden,
            backbone_attention_mask,
            stage_output.stage_tokens,
        )

        state = (
            torch.from_numpy(np.array(state)).to(
                last_hidden.device, dtype=next(self.action_model.parameters()).dtype
            )
            if state is not None
            else None
        )
        conditioned_hidden = conditioned_hidden.to(dtype=next(self.action_model.parameters()).dtype)
        with torch.autocast("cuda", dtype=torch.float32):
            requested_steps = kwargs.get("num_inference_timesteps", kwargs.get("num_ddim_steps"))
            pred_actions = self.action_model.predict_action(
                conditioned_hidden,
                state,
                encoder_attention_mask=conditioned_mask,
                num_inference_timesteps=requested_steps,
            )

        out = {
            "normalized_actions": pred_actions.detach().float().cpu().numpy(),
            "stage_goal_latent": stage_output.predicted_goal.detach().float().cpu().numpy(),
            "predicted_stage_id": stage_output.stage_ids.detach().cpu().numpy(),
        }
        if stage_output.stage_logits is not None:
            out["predicted_stage_logits"] = stage_output.stage_logits.detach().float().cpu().numpy()
        return out
