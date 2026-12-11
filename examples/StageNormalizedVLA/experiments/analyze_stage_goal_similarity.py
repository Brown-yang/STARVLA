"""Reproduce the paired stage-goal analysis shown in paper Figure 8.

The input is an NPZ containing one record per state with arrays
``predicted_goal [N,D]``, ``action_chunk [N,H,A]`` (or ``[N,HA]``),
``true_stage_end [N,D]``, ``task [N]`` and ``stage [N]``.  Pairs are formed
only within an identical task and semantic stage.  Pair selection is
deterministic and its exact indices are retained in the output CSV.

The paper does not specify its action normalization formula.  This
reproduction standardizes each action dimension by the dataset standard
deviation and reports RMS pairwise divergence.  The choice is written into
the summary artifact instead of silently assuming an unpublished formula.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def _cosine_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    return np.sum(x * y, axis=1) / np.maximum(denom, 1e-12)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = (start + stop - 1) / 2.0
        start = stop
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    rx, ry = _average_ranks(np.asarray(x)), _average_ranks(np.asarray(y))
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _load_records(path: str | Path):
    path = Path(path)
    if path.suffix.lower() != ".jsonl":
        data = np.load(path, allow_pickle=True)
        required = {"predicted_goal", "action_chunk", "true_stage_end", "task", "stage"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"missing arrays in {path}: {sorted(missing)}")
        return (
            np.asarray(data["predicted_goal"], dtype=np.float64),
            np.asarray(data["action_chunk"], dtype=np.float64),
            np.asarray(data["true_stage_end"], dtype=np.float64),
            np.asarray(data["task"]).astype(str),
            np.asarray(data["stage"]).astype(str),
        )

    rows = []
    for line_number, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {path}:{line_number}") from exc
        if row.get("event") == "stage_prediction":
            rows.append(row)
    required = {
        "predicted_stage_goal",
        "subsequent_action_chunk",
        "true_stage_end_latent",
        "task_id",
        "oracle_stage_id",
    }
    missing_counts = {
        key: sum(key not in row for row in rows)
        for key in sorted(required)
        if any(key not in row for row in rows)
    }
    if not rows or missing_counts:
        raise ValueError(
            f"Figure-8 JSONL requires aligned rollout oracle fields; "
            f"records={len(rows)}, missing_counts={missing_counts}"
        )
    return (
        np.asarray([row["predicted_stage_goal"] for row in rows], dtype=np.float64),
        np.asarray([row["subsequent_action_chunk"] for row in rows], dtype=np.float64),
        np.asarray([row["true_stage_end_latent"] for row in rows], dtype=np.float64),
        np.asarray([row["task_id"] for row in rows]).astype(str),
        np.asarray([row["oracle_stage_id"] for row in rows]).astype(str),
    )


def analyze(path: str | Path, *, max_pairs: int = 20000, seed: int = 0):
    predicted, actions, true_end, tasks, stages = _load_records(path)
    actions = actions.reshape(actions.shape[0], -1)
    lengths = {len(predicted), len(true_end), len(actions), len(tasks), len(stages)}
    if len(lengths) != 1:
        raise ValueError(f"record arrays have inconsistent lengths: {sorted(lengths)}")

    candidates: list[tuple[int, int]] = []
    for task, stage in sorted(set(zip(tasks.tolist(), stages.tolist()))):
        indices = np.flatnonzero((tasks == task) & (stages == stage))
        candidates.extend(
            (int(indices[left]), int(indices[right]))
            for left in range(len(indices))
            for right in range(left + 1, len(indices))
        )
    if not candidates:
        raise ValueError("no within-task, within-stage pairs are available")
    if max_pairs <= 0:
        raise ValueError("max_pairs must be positive")
    candidate_pair_count = len(candidates)
    if len(candidates) > max_pairs:
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.choice(len(candidates), size=max_pairs, replace=False))
        candidates = [candidates[int(index)] for index in chosen]

    left = np.asarray([pair[0] for pair in candidates], dtype=np.int64)
    right = np.asarray([pair[1] for pair in candidates], dtype=np.int64)
    action_scale = np.std(actions, axis=0)
    action_scale = np.where(action_scale > 1e-8, action_scale, 1.0)
    action_divergence = np.sqrt(np.mean(((actions[left] - actions[right]) / action_scale) ** 2, axis=1))
    predicted_similarity = _cosine_rows(predicted[left], predicted[right])
    target_similarity = _cosine_rows(true_end[left], true_end[right])

    rows = [
        {
            "left_index": int(i),
            "right_index": int(j),
            "task": tasks[i],
            "stage": stages[i],
            "predicted_goal_similarity": float(ps),
            "action_chunk_divergence": float(ad),
            "true_stage_end_similarity": float(ts),
        }
        for i, j, ps, ad, ts in zip(
            left, right, predicted_similarity, action_divergence, target_similarity
        )
    ]
    control_rho = spearman(predicted_similarity, action_divergence)
    target_rho = spearman(predicted_similarity, target_similarity)
    summary = {
        "source": str(path),
        "records": int(len(predicted)),
        "candidate_pairs": int(candidate_pair_count),
        "analyzed_pairs": int(len(rows)),
        "pair_scope": "same_task_and_semantic_stage",
        "pair_sampling_seed": int(seed),
        "action_divergence": "RMS L2 after per-action-dimension dataset-std normalization",
        "spearman_predicted_goal_vs_action_divergence": control_rho if np.isfinite(control_rho) else None,
        "spearman_predicted_goal_vs_true_stage_end_similarity": target_rho if np.isfinite(target_rho) else None,
    }
    return rows, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--pairs-output", default="paper/results/stage_goal_similarity_pairs.csv")
    parser.add_argument("--summary-output", default="paper/results/stage_goal_similarity_summary.json")
    parser.add_argument("--max-pairs", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    rows, summary = analyze(args.input, max_pairs=args.max_pairs, seed=args.seed)

    pairs_path = Path(args.pairs_output)
    pairs_path.parent.mkdir(parents=True, exist_ok=True)
    with pairs_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary_path = Path(args.summary_output)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {len(rows)} Figure-8 pairs to {pairs_path} and {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
