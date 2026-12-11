"""Render the runnable paper figures from strict result CSV artifacts."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def figure5(source: Path, output: Path) -> None:
    rows = _rows(source)
    methods = list(dict.fromkeys(row["method"] for row in rows))
    tasks = sorted({int(row["task_id"]) for row in rows})
    if len(methods) != 5 or tasks != list(range(10)) or len(rows) != 50:
        raise ValueError(f"Figure 5 requires five methods x ten tasks; got {len(rows)} rows")
    task_names = {
        int(row["task_id"]): row["task"] for row in rows if row["method"] == methods[0]
    }
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(15, 5.5))
    x = np.arange(10)
    width = 0.16
    for index, method in enumerate(methods):
        selected = {int(row["task_id"]): row for row in rows if row["method"] == method}
        means = np.asarray([float(selected[task]["success_rate"]) for task in tasks])
        lows = np.asarray([float(selected[task]["ci_low"]) for task in tasks])
        highs = np.asarray([float(selected[task]["ci_high"]) for task in tasks])
        ax.bar(
            x + (index - 2) * width,
            means * 100,
            width,
            label=method,
            yerr=np.vstack(((means - lows) * 100, (highs - means) * 100)),
            capsize=2,
        )
    ax.set_ylabel("Task success (%)")
    ax.set_xticks(x, [task_names[task] for task in tasks], rotation=28, ha="right")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def figure6_available(latent_source: Path, curve_source: Path, output: Path) -> None:
    latent_rows = _rows(latent_source)
    curve_rows = _rows(curve_source)
    # Silhouette is global and repeated for each stage; keep one observation
    # per independently trained experiment/seed before computing mean/std.
    silhouettes = {}
    for row in latent_rows:
        key = (row["experiment"], row["seed"])
        silhouettes.setdefault(key, float(row["silhouette_score"]))
    by_target = defaultdict(list)
    for (experiment, _seed), value in silhouettes.items():
        if experiment.startswith("fixed_horizon_wm"):
            by_target["Fixed-H"].append(value)
        elif experiment.startswith("stage_normalized_wm"):
            by_target["Stage-Norm."].append(value)
    if set(by_target) != {"Fixed-H", "Stage-Norm."} or any(len(values) != 3 for values in by_target.values()):
        raise ValueError(f"Figure 6(a) requires three seeds per target: {dict(by_target)}")

    curve = defaultdict(lambda: defaultdict(list))
    for row in curve_rows:
        curve[row["experiment"]][float(row["training_progress"])].append(float(row["success_rate"]))
    expected_methods = {"stage_flow_without_proximal", "stage_normalized_wm_full_spf"}
    if set(curve) != expected_methods:
        raise ValueError(f"Figure 6(c) method mismatch: {set(curve)}")

    plt = _pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.6]})
    labels = ["Fixed-H", "Stage-Norm."]
    means = [np.mean(by_target[label]) for label in labels]
    stds = [np.std(by_target[label], ddof=1) for label in labels]
    axes[0].bar(labels, means, yerr=stds, capsize=4, color=["#999999", "#377eb8"])
    axes[0].set_ylim(-1, 1)
    axes[0].set_ylabel("Silhouette score")
    axes[0].set_title("(a) Latent separation")

    axes[1].axis("off")
    axes[1].text(
        0.5,
        0.5,
        "(b) Tracker stage F1\n\nNot reproducible:\naligned rollout oracle\nwas not supplied",
        ha="center",
        va="center",
        transform=axes[1].transAxes,
    )

    names = {
        "stage_normalized_wm_full_spf": "Full SG-Prox",
        "stage_flow_without_proximal": "No proximal",
    }
    for method in ["stage_normalized_wm_full_spf", "stage_flow_without_proximal"]:
        progress = sorted(curve[method])
        values = np.asarray([curve[method][point] for point in progress])
        if values.shape != (5, 3):
            raise ValueError(f"Figure 6(c) requires five checkpoints x three seeds for {method}: {values.shape}")
        mean, std = values.mean(axis=1), values.std(axis=1, ddof=1)
        axes[2].plot(np.asarray(progress) * 100, mean * 100, marker="o", label=names[method])
        axes[2].fill_between(np.asarray(progress) * 100, (mean - std) * 100, (mean + std) * 100, alpha=0.2)
    axes[2].set_xlabel("Training progress (%)")
    axes[2].set_ylabel("LIBERO-Goal success (%)")
    axes[2].set_title("(c) Held-out flow stability")
    axes[2].legend()
    axes[2].grid(alpha=0.25)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("paper/results"))
    parser.add_argument("--output-dir", type=Path, default=Path("paper/figures/reproduction"))
    args = parser.parse_args(argv)
    figure5(
        args.results_dir / "figure5_per_task_libero_goal.csv",
        args.output_dir / "figure5_per_task_libero_goal.png",
    )
    figure6_available(
        args.results_dir / "latent_quality.csv",
        args.results_dir / "flow_stability_curve.csv",
        args.output_dir / "figure6_available_diagnostics.png",
    )
    print(f"Wrote reproduction figures to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
