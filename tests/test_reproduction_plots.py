import csv
import importlib.util
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "examples/StageNormalizedVLA/experiments/plot_reproduction_figures.py"
)
SPEC = importlib.util.spec_from_file_location("plot_reproduction_figures", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_renders_strict_figure5_and_available_figure6(tmp_path):
    figure5_rows = []
    for method_id, method in enumerate(["BC", "Label", "Fixed-H", "Stage-Norm.", "Full"]):
        for task in range(10):
            figure5_rows.append(
                {
                    "method": method,
                    "artifact_id": method.lower(),
                    "task_id": task,
                    "task": f"task {task}",
                    "seeds": 3,
                    "eval_episodes": 150,
                    "success_rate": 0.4 + method_id * 0.05,
                    "ci_low": 0.35 + method_id * 0.05,
                    "ci_high": 0.45 + method_id * 0.05,
                    "bootstrap_samples": 100,
                }
            )
    figure5_csv = tmp_path / "figure5.csv"
    _write(figure5_csv, figure5_rows)
    MODULE.figure5(figure5_csv, tmp_path / "figure5.png")
    assert (tmp_path / "figure5.png").stat().st_size > 0
    assert (tmp_path / "figure5.pdf").stat().st_size > 0

    latent_rows = []
    for method in ("fixed_horizon_wm", "stage_normalized_wm"):
        for seed in (42, 43, 44):
            for stage in ("approach", "grasp"):
                latent_rows.append(
                    {
                        "experiment": f"{method}_seed{seed}",
                        "seed": seed,
                        "checkpoint": "bc.pt",
                        "config": "config.yaml",
                        "target_type": method,
                        "stage_name": stage,
                        "silhouette_score": 0.4 if method.startswith("fixed") else 0.7,
                        "intra_stage_distance": 1.0,
                        "inter_stage_distance": 2.0,
                        "artifact_path": "latent.csv",
                    }
                )
    latent_csv = tmp_path / "latent.csv"
    _write(latent_csv, latent_rows)

    curve_rows = []
    for method in ("stage_flow_without_proximal", "stage_normalized_wm_full_spf"):
        for seed in (42, 43, 44):
            for step in (20000, 40000, 60000, 80000, 100000):
                curve_rows.append(
                    {
                        "experiment": method,
                        "seed": seed,
                        "checkpoint_step": step,
                        "training_progress": step / 100000,
                        "tasks": 10,
                        "episodes_per_task": 10,
                        "success_rate": step / 200000,
                        "artifact_path": "episodes.jsonl",
                    }
                )
    curve_csv = tmp_path / "curve.csv"
    _write(curve_csv, curve_rows)
    MODULE.figure6_available(latent_csv, curve_csv, tmp_path / "figure6.png")
    assert (tmp_path / "figure6.png").stat().st_size > 0
    assert (tmp_path / "figure6.pdf").stat().st_size > 0
