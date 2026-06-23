"""Stage-normalized latent world-model utilities.

This module implements the core idea in ``current_idea_stage_normalized_vla.md``:
predict the current semantic stage completion transition

    delta_z_t^K = z_end(K) - z_t

instead of a fixed-horizon future latent.  The predicted stage goal can then be
projected into action-side conditioning tokens for flow-matching action heads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class StageWorldModelOutput:
    """Container for stage-normalized world-model outputs."""

    current_latent: torch.Tensor
    predicted_delta: torch.Tensor
    predicted_goal: torch.Tensor
    predicted_next: Optional[torch.Tensor]
    stage_tokens: torch.Tensor
    stage_ids: torch.Tensor
    stage_logits: Optional[torch.Tensor] = None
    target_delta: Optional[torch.Tensor] = None
    stage_loss: Optional[torch.Tensor] = None
    stage_tracker_loss: Optional[torch.Tensor] = None
    dynamics_loss: Optional[torch.Tensor] = None
    progress_reward: Optional[torch.Tensor] = None


class StageNormalizedWorldModel(nn.Module):
    """Predict current-stage completion transitions in latent space.

    Args:
        latent_dim: Dimension of the pooled VLM/VLA latent ``z_t``.
        action_dim: Robot action dimension.
        action_horizon: Number of action steps used by the action head.
        num_stages: Number of semantic stage ids supported by the embedding.
        hidden_dim: MLP hidden dimension.
        num_stage_tokens: Number of action-side conditioning tokens to emit.
        action_conditioning: Whether demo/candidate actions are part of the
            world-model input.  Keeping this configurable makes ablations
            between pure stage target conditioning and action-conditioned
            dynamics straightforward.
        use_stage_tracker: Whether to learn an online stage tracker
            ``g_phi(z_t) -> K_t``.  When stage ids are absent at inference, the
            predicted id is used instead of a hard-coded stage.
    """

    def __init__(
        self,
        *,
        latent_dim: int,
        action_dim: int,
        action_horizon: int,
        num_stages: int = 16,
        hidden_dim: int = 1024,
        num_stage_tokens: int = 1,
        action_conditioning: bool = True,
        reward_alpha: float = 0.1,
        use_stage_tracker: bool = True,
        stage_teacher_forcing_ratio: float = 1.0,
        condition_mode: str = "stage_goal",
        use_stage_condition: bool = True,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.num_stages = int(num_stages)
        self.hidden_dim = int(hidden_dim)
        self.num_stage_tokens = int(num_stage_tokens)
        self.action_conditioning = bool(action_conditioning)
        self.reward_alpha = float(reward_alpha)
        self.use_stage_tracker = bool(use_stage_tracker)
        self.stage_teacher_forcing_ratio = float(stage_teacher_forcing_ratio)
        if not 0.0 <= self.stage_teacher_forcing_ratio <= 1.0:
            raise ValueError("stage_teacher_forcing_ratio must be in [0, 1].")
        self.condition_mode = str(condition_mode)
        if self.condition_mode not in {"stage_goal", "stage_label"}:
            raise ValueError("condition_mode must be `stage_goal` or `stage_label`.")
        self.use_stage_condition = bool(use_stage_condition)

        self.stage_embedding = nn.Embedding(self.num_stages, self.hidden_dim)
        self.stage_history_norm = nn.LayerNorm(self.latent_dim)
        self.stage_tracker = nn.GRU(
            input_size=self.latent_dim,
            hidden_size=self.hidden_dim,
            batch_first=True,
        )
        self.stage_predictor = nn.Linear(self.hidden_dim, self.num_stages)
        # The stage-completion goal must be available before an action is
        # generated, so it must never consume the demonstration action.  Action
        # conditioning belongs to the separate dynamics model D(z_t, a).
        input_dim = self.latent_dim + self.hidden_dim

        self.delta_predictor = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.latent_dim),
        )
        self.dynamics_predictor = None
        if self.action_conditioning:
            dynamics_input_dim = self.latent_dim + self.action_horizon * self.action_dim
            self.dynamics_predictor = nn.Sequential(
                nn.LayerNorm(dynamics_input_dim),
                nn.Linear(dynamics_input_dim, self.hidden_dim),
                nn.GELU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.GELU(),
                nn.Linear(self.hidden_dim, self.latent_dim),
            )
        self.goal_token_projector = nn.Sequential(
            nn.LayerNorm(self.latent_dim + self.hidden_dim),
            nn.Linear(self.latent_dim + self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.num_stage_tokens * self.latent_dim),
        )
        self.stage_label_projector = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.num_stage_tokens * self.latent_dim),
        )

    def _stage_ids(
        self,
        current_latent: torch.Tensor,
        stage_ids: Optional[torch.Tensor],
        supervision_mask: Optional[torch.Tensor] = None,
        stage_history_latents: Optional[torch.Tensor] = None,
        supervision_weights: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        batch_size = current_latent.shape[0]
        device = current_latent.device
        stage_logits = None
        if self.use_stage_tracker:
            tracker_inputs = (
                stage_history_latents
                if stage_history_latents is not None
                else current_latent.unsqueeze(1)
            )
            if tracker_inputs.ndim != 3 or tracker_inputs.shape[0] != batch_size:
                raise ValueError(
                    "stage_history_latents must be [B, M, D]; "
                    f"got {tuple(tracker_inputs.shape)}."
                )
            if tracker_inputs.shape[-1] != self.latent_dim:
                raise ValueError(
                    f"stage history latent dim must be {self.latent_dim}, got {tracker_inputs.shape[-1]}."
                )
            _, hidden = self.stage_tracker(self.stage_history_norm(tracker_inputs))
            stage_logits = self.stage_predictor(hidden[-1])
        stage_tracker_loss = None

        if stage_ids is None:
            if stage_logits is None:
                resolved = torch.zeros(batch_size, device=device, dtype=torch.long)
            else:
                resolved = stage_logits.argmax(dim=-1)
            return resolved, stage_logits, stage_tracker_loss

        stage_ids = stage_ids.to(device=device, dtype=torch.long).view(-1)
        if stage_ids.numel() != batch_size:
            raise ValueError(f"stage_ids must have batch size {batch_size}, got {stage_ids.numel()}.")
        stage_ids = stage_ids.clamp(min=0, max=self.num_stages - 1)
        if supervision_mask is None:
            supervision_mask = torch.ones(batch_size, device=device, dtype=torch.bool)
        else:
            supervision_mask = supervision_mask.to(device=device, dtype=torch.bool).view(-1)
            if supervision_mask.numel() != batch_size:
                raise ValueError(
                    f"supervision_mask must have batch size {batch_size}, got {supervision_mask.numel()}."
                )
        if supervision_weights is None:
            supervision_weights = torch.ones(batch_size, device=device, dtype=torch.float32)
        else:
            supervision_weights = supervision_weights.to(device=device, dtype=torch.float32).view(-1)
            if supervision_weights.numel() != batch_size:
                raise ValueError(
                    f"supervision_weights must have batch size {batch_size}, got {supervision_weights.numel()}."
                )
            supervision_weights = supervision_weights.clamp_min(0.0)
        resolved = stage_ids
        if stage_logits is not None:
            predicted = stage_logits.argmax(dim=-1)
            teacher_mask = supervision_mask
            if self.training and self.stage_teacher_forcing_ratio < 1.0:
                teacher_mask = teacher_mask & (
                    torch.rand(batch_size, device=device) < self.stage_teacher_forcing_ratio
                )
            resolved = torch.where(teacher_mask, stage_ids, predicted)
            if supervision_mask.any():
                per_sample_ce = F.cross_entropy(
                    stage_logits[supervision_mask].float(),
                    stage_ids[supervision_mask],
                    reduction="none",
                )
                valid_weights = supervision_weights[supervision_mask]
                stage_tracker_loss = (per_sample_ce * valid_weights).sum() / valid_weights.sum().clamp_min(
                    1e-6
                )
        return resolved, stage_logits, stage_tracker_loss

    def _action_features(self, actions: Optional[torch.Tensor], batch_size: int, dtype: torch.dtype) -> torch.Tensor:
        if not self.action_conditioning:
            return torch.empty(batch_size, 0, device=self.stage_embedding.weight.device, dtype=dtype)
        if actions is None:
            raise ValueError("actions are required when action_conditioning=True.")
        if actions.ndim != 3:
            raise ValueError(f"actions must be [B, T, A], got shape {tuple(actions.shape)}.")
        actions = actions[:, -self.action_horizon :, :]
        if actions.shape[1] < self.action_horizon:
            pad = self.action_horizon - actions.shape[1]
            actions = F.pad(actions, (0, 0, pad, 0))
        return actions.reshape(batch_size, self.action_horizon * self.action_dim).to(dtype=dtype)

    def forward(
        self,
        current_latent: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        stage_ids: Optional[torch.Tensor] = None,
        target_goal_latent: Optional[torch.Tensor] = None,
        action_target_latent: Optional[torch.Tensor] = None,
        supervision_mask: Optional[torch.Tensor] = None,
        stage_history_latents: Optional[torch.Tensor] = None,
        supervision_weights: Optional[torch.Tensor] = None,
    ) -> StageWorldModelOutput:
        """Predict stage completion target and optional MSE loss."""

        if current_latent.ndim != 2:
            raise ValueError(f"current_latent must be [B, D], got shape {tuple(current_latent.shape)}.")

        batch_size = current_latent.shape[0]
        stage_ids, stage_logits, stage_tracker_loss = self._stage_ids(
            current_latent,
            stage_ids,
            supervision_mask=supervision_mask,
            stage_history_latents=stage_history_latents,
            supervision_weights=supervision_weights,
        )
        stage_emb = self.stage_embedding(stage_ids).to(dtype=current_latent.dtype)
        if not self.use_stage_condition:
            stage_emb = torch.zeros_like(stage_emb)

        predictor_input = torch.cat([current_latent, stage_emb], dim=-1)
        predicted_delta = self.delta_predictor(predictor_input)
        predicted_goal = current_latent + predicted_delta

        predicted_next = None
        dynamics_loss = None
        if self.dynamics_predictor is not None and actions is not None:
            action_features = self._action_features(actions, batch_size, current_latent.dtype).to(current_latent.device)
            dynamics_delta = self.dynamics_predictor(torch.cat([current_latent, action_features], dim=-1))
            predicted_next = current_latent + dynamics_delta
            if action_target_latent is not None:
                action_target_latent = action_target_latent.to(
                    device=current_latent.device, dtype=current_latent.dtype
                )
                if action_target_latent.shape != current_latent.shape:
                    raise ValueError(
                        "action_target_latent must match current_latent shape; "
                        f"got {tuple(action_target_latent.shape)} vs {tuple(current_latent.shape)}."
                    )
                dynamics_loss = F.mse_loss(dynamics_delta, action_target_latent - current_latent.detach())

        if self.condition_mode == "stage_label":
            stage_tokens = self.stage_label_projector(stage_emb)
        else:
            token_input = torch.cat([predicted_goal, stage_emb], dim=-1)
            stage_tokens = self.goal_token_projector(token_input)
        stage_tokens = stage_tokens.view(batch_size, self.num_stage_tokens, self.latent_dim)

        stage_loss = None
        progress_reward = None
        target_delta = None
        if target_goal_latent is not None:
            target_goal_latent = target_goal_latent.to(device=current_latent.device, dtype=current_latent.dtype)
            if target_goal_latent.shape != current_latent.shape:
                raise ValueError(
                    "target_goal_latent must match current_latent shape; "
                    f"got {tuple(target_goal_latent.shape)} vs {tuple(current_latent.shape)}."
                )
            target_delta = target_goal_latent - current_latent.detach()
            if supervision_mask is None:
                per_sample_stage_loss = (predicted_delta - target_delta).square().mean(dim=-1)
                if supervision_weights is None:
                    stage_loss = per_sample_stage_loss.mean()
                else:
                    weights = supervision_weights.to(
                        device=current_latent.device, dtype=per_sample_stage_loss.dtype
                    ).view(-1).clamp_min(0.0)
                    stage_loss = (per_sample_stage_loss * weights).sum() / weights.sum().clamp_min(1e-6)
            else:
                valid = supervision_mask.to(device=current_latent.device, dtype=torch.bool).view(-1)
                if valid.any():
                    per_sample_stage_loss = (predicted_delta[valid] - target_delta[valid]).square().mean(dim=-1)
                    weights = (
                        supervision_weights.to(
                            device=current_latent.device, dtype=per_sample_stage_loss.dtype
                        ).view(-1)[valid]
                        if supervision_weights is not None
                        else torch.ones_like(per_sample_stage_loss)
                    )
                    stage_loss = (per_sample_stage_loss * weights).sum() / weights.sum().clamp_min(1e-6)

        # This is the action-dependent reward from the paper: D(z_t, a) is
        # compared with the *predicted* semantic stage goal.  It is intentionally
        # distinct from the stage-goal prediction loss above.
        if predicted_next is not None and action_target_latent is not None:
            progress_reward = self.stage_progress_reward(
                current_latent=current_latent,
                predicted_next_latent=predicted_next,
                target_goal_latent=predicted_goal,
            )

        return StageWorldModelOutput(
            current_latent=current_latent,
            predicted_delta=predicted_delta,
            predicted_goal=predicted_goal,
            predicted_next=predicted_next,
            stage_tokens=stage_tokens,
            stage_ids=stage_ids,
            stage_logits=stage_logits,
            target_delta=target_delta,
            stage_loss=stage_loss,
            stage_tracker_loss=stage_tracker_loss,
            dynamics_loss=dynamics_loss,
            progress_reward=progress_reward,
        )

    def stage_progress_reward(
        self,
        *,
        current_latent: torch.Tensor,
        predicted_next_latent: torch.Tensor,
        target_goal_latent: torch.Tensor,
    ) -> torch.Tensor:
        """Dense latent progress reward from the idea document.

        r_stage(a) = cos(z_next - z_t, z_goal - z_t)
                     - alpha * ||z_next - z_goal||_2
        """

        induced_delta = predicted_next_latent - current_latent
        target_delta = target_goal_latent - current_latent
        alignment = F.cosine_similarity(induced_delta, target_delta, dim=-1)
        distance = torch.linalg.vector_norm(predicted_next_latent - target_goal_latent, dim=-1)
        return alignment - self.reward_alpha * distance
