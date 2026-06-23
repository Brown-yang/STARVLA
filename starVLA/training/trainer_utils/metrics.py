"""Small metric helpers shared by training loops."""

from __future__ import annotations

from typing import Any

import torch


def collect_scalar_metrics(output_dict: dict[str, Any], *, skip_keys: set[str] | None = None) -> dict[str, float]:
    """Collect scalar tensor values from a model output dictionary.

    Frameworks may return auxiliary scalar tensors such as stage world-model
    losses or flow-stability metrics. Training loops use this helper so those
    metrics are logged consistently without coupling the trainer to a specific
    framework implementation.
    """

    skip_keys = skip_keys or {"action_loss"}
    metrics: dict[str, float] = {}
    for key, value in output_dict.items():
        if key in skip_keys or not torch.is_tensor(value):
            continue
        if value.numel() == 1:
            metrics[key] = value.detach().float().item()
    return metrics
