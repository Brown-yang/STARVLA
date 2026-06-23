"""Flow-matching loss helpers shared by action heads."""

from __future__ import annotations

import torch


def stage_guided_flow_loss(
    *,
    pred_velocity: torch.Tensor,
    target_velocity: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
    reference_velocity: torch.Tensor | None = None,
    proximal_weight: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Compute reward-weighted flow loss with optional proximal velocity term."""

    per_sample_flow = ((pred_velocity - target_velocity) ** 2).mean(dim=(1, 2))
    if sample_weight is not None:
        sample_weight = sample_weight.to(device=per_sample_flow.device, dtype=per_sample_flow.dtype).view(-1)
        if sample_weight.numel() != per_sample_flow.numel():
            raise ValueError(
                f"sample_weight must have batch size {per_sample_flow.numel()}, got {sample_weight.numel()}."
            )
        flow_loss = (per_sample_flow * sample_weight).mean()
    else:
        flow_loss = per_sample_flow.mean()

    loss = flow_loss
    out = {
        "loss": loss,
        "flow_loss": flow_loss,
        "per_sample_flow_loss": per_sample_flow,
    }

    if reference_velocity is not None and proximal_weight > 0:
        proximal_loss = ((pred_velocity - reference_velocity) ** 2).mean()
        loss = flow_loss + float(proximal_weight) * proximal_loss
        out["loss"] = loss
        out["proximal_loss"] = proximal_loss

    return out
