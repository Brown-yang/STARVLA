"""Analyze latent transition quality for StageNormalizedVLA.

Inputs can be either:
- CSV with columns: experiment,seed,checkpoint,config,target_type,stage_name,
  artifact_path, and vector columns prefixed by ``z_`` or ``latent_``.
- NPZ with arrays: latents [N, D], stage_name [N] or stage_id [N].

The output matches ``results_schema/latent_quality.csv``.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np


LATENT_QUALITY_COLUMNS = [
    "experiment",
    "seed",
    "checkpoint",
    "config",
    "target_type",
    "stage_name",
    "silhouette_score",
    "intra_stage_distance",
    "inter_stage_distance",
    "artifact_path",
]


def _pairwise_distances(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    diff = x[:, None, :] - y[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def _mean_pairwise(x: np.ndarray) -> float:
    if len(x) <= 1:
        return 0.0
    distances = _pairwise_distances(x, x)
    mask = ~np.eye(len(x), dtype=bool)
    return float(distances[mask].mean())


def silhouette_score(latents: np.ndarray, labels: np.ndarray) -> float:
    """Compute a simple Euclidean silhouette score without sklearn."""

    unique = np.unique(labels)
    if len(unique) < 2 or len(latents) < 2:
        return 0.0

    scores = []
    for idx, latent in enumerate(latents):
        same = labels == labels[idx]
        same[idx] = False
        a = float(np.linalg.norm(latents[same] - latent, axis=1).mean()) if np.any(same) else 0.0

        b_values = []
        for label in unique:
            if label == labels[idx]:
                continue
            other = labels == label
            if np.any(other):
                b_values.append(float(np.linalg.norm(latents[other] - latent, axis=1).mean()))
        b = min(b_values) if b_values else 0.0
        denom = max(a, b)
        scores.append(0.0 if denom == 0 else (b - a) / denom)
    return float(np.mean(scores))


def load_latent_records(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    path = Path(path)
    metadata: dict[str, Any] = {
        "experiment": "",
        "seed": "",
        "checkpoint": "",
        "config": "",
        "target_type": "",
        "artifact_path": str(path),
    }

    if path.suffix.lower() == ".npz":
        data = np.load(path, allow_pickle=True)
        latents = np.asarray(data["latents"], dtype=np.float32)
        if "stage_name" in data:
            labels = np.asarray(data["stage_name"]).astype(str)
        else:
            labels = np.asarray(data["stage_id"]).astype(str)
        for key in metadata:
            if key in data:
                value = data[key]
                metadata[key] = str(value.item() if value.shape == () else value[0])
        return latents, labels, metadata

    rows = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    if not rows:
        raise ValueError(f"No rows found in {path}")

    latent_keys = [key for key in rows[0] if key.startswith("z_") or key.startswith("latent_")]
    if not latent_keys:
        raise ValueError("CSV must contain latent vector columns prefixed by z_ or latent_.")

    latents = np.asarray([[float(row[key]) for key in latent_keys] for row in rows], dtype=np.float32)
    labels = np.asarray([row.get("stage_name") or row.get("stage_id") or "stage" for row in rows]).astype(str)
    for key in metadata:
        metadata[key] = rows[0].get(key, metadata[key])
    return latents, labels, metadata


def summarize_latent_quality(path: str | Path) -> list[dict[str, Any]]:
    latents, labels, metadata = load_latent_records(path)
    unique = np.unique(labels)
    global_silhouette = silhouette_score(latents, labels)

    rows = []
    for label in unique:
        current = latents[labels == label]
        other = latents[labels != label]
        intra = _mean_pairwise(current)
        inter = float(_pairwise_distances(current, other).mean()) if len(other) else 0.0
        rows.append(
            {
                **metadata,
                "stage_name": str(label),
                "silhouette_score": f"{global_silhouette:.6f}",
                "intra_stage_distance": f"{intra:.6f}",
                "inter_stage_distance": f"{inter:.6f}",
            }
        )
    return rows


def write_rows(rows: list[dict[str, Any]], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LATENT_QUALITY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in LATENT_QUALITY_COLUMNS})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        required=True,
        nargs="+",
        help="One or more CSV/NPZ latent transition artifacts.",
    )
    parser.add_argument(
        "--output",
        default="examples/StageNormalizedVLA/results_schema/latent_quality.csv",
    )
    args = parser.parse_args(argv)
    rows = []
    for input_path in args.input:
        rows.extend(summarize_latent_quality(input_path))
    write_rows(rows, args.output)
    print(f"Wrote {len(rows)} latent-quality rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
