"""Small CSV artifact writers used by StageNormalizedVLA experiments."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Iterable

import torch


def _to_rows(
    *,
    experiment: str,
    seed: str | int,
    checkpoint: str,
    config: str,
    target_type: str,
    stage_names: Iterable[str],
    vectors: torch.Tensor,
):
    vectors = vectors.detach().float().cpu()
    for idx, vector in enumerate(vectors):
        row = {
            "experiment": experiment,
            "seed": seed,
            "checkpoint": checkpoint,
            "config": config,
            "target_type": target_type,
            "stage_name": list(stage_names)[idx],
        }
        for dim, value in enumerate(vector.tolist()):
            row[f"z_{dim}"] = value
        yield row


def append_latent_transition_rows(
    *,
    output_path: str | Path,
    vectors: torch.Tensor,
    stage_names: Iterable[str],
    experiment: str = "",
    seed: str | int = "",
    checkpoint: str = "",
    config: str = "",
    target_type: str = "",
) -> None:
    """Append latent transition vectors to a CSV artifact.

    The resulting file can be passed directly to
    ``examples/StageNormalizedVLA/experiments/analyze_latent_quality.py``.
    """

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stage_names = list(stage_names)
    if vectors.shape[0] != len(stage_names):
        raise ValueError(f"vectors batch size {vectors.shape[0]} != stage_names length {len(stage_names)}")

    rows = list(
        _to_rows(
            experiment=experiment,
            seed=seed,
            checkpoint=checkpoint,
            config=config,
            target_type=target_type,
            stage_names=stage_names,
            vectors=vectors,
        )
    )
    if not rows:
        return

    write_header = not output_path.exists() or os.path.getsize(output_path) == 0
    with open(output_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
