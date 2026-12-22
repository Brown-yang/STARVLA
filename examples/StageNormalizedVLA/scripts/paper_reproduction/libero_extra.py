"""Validate Spatial/Object data and report paired results for one budget at a time."""
import csv
import json
from pathlib import Path

import numpy as np

from examples.StageNormalizedVLA.experiments.compare_rollouts import load_episodes, paired_rows
from examples.StageNormalizedVLA.experiments.train_paper import EXTRA_LIBERO, HORIZONS
from examples.StageNormalizedVLA.scripts.paper_reproduction.export_evidence import write_csv


def _load(root, runs, suite, seed, variant, split):
    name = f"{suite}_{variant}_s{seed}"
    directory = root / name / split
    ckpt = (runs / name / "final_model/pytorch_model.pt").resolve()
    bc = (runs / f"{suite}_bc_s{seed}/final_model/pytorch_model.pt").resolve()
    recipe = json.loads((runs / name / "paper_recipe.json").read_text())
    fixed = variant.startswith("fixed_h")
    expected = {
        "run_id": name, "seed": seed, "datasets.vla_data.data_mix": suite,
        "trainer.max_train_steps": 5000 if seed == 44 else 15000,
        "trainer.pretrained_checkpoint": str(bc),
        "framework.stage_flow_optimization.enabled": variant == "full",
        "framework.stage_flow_optimization.reward_weighting": True,
        "framework.stage_flow_optimization.proximal_weight": 0.05,
        "framework.stage_world_model.dynamics_loss_weight": 0.1 if variant == "full" else 0.0,
        "datasets.vla_data.sampling_seed": seed,
        "framework.stage_world_model.target_mode": "fixed_horizon" if fixed else "stage_completion",
        "datasets.vla_data.matched_target_max_horizon": 32,
        "datasets.vla_data.fixed_horizon_target.horizon": int(variant[7:]) if fixed else 8,
    }
    for field, value in expected.items():
        if recipe.get(field) != value:
            raise ValueError(f"{name}: unexpected recipe field {field}")
    data = load_episodes(directory)
    resets = range(10) if split == "val" else range(10, 50)
    expected_grid = {(task, r) for task in range(10) for r in resets}
    if len(data) != len(expected_grid) or {(row["task_id"], key[-1]) for key, row in data.items()} != expected_grid:
        raise ValueError(f"Incomplete task/reset grid: {directory}")
    tasks, videos = {}, set()
    for key, row in data.items():
        task_id = row["task_id"]
        if (key[:2] != ("libero", suite) or key[3] != 7 or Path(row["checkpoint"]).resolve() != ckpt
                or tasks.setdefault(task_id, key[2]) != key[2]):
            raise ValueError(f"Wrong suite, task, seed or checkpoint: {directory} {key}")
        video = row.get("video")
        if video in videos:
            raise ValueError(f"Duplicate video for {directory} {key}")
        videos.add(video)
        if not video or Path(video).name != video or not (directory / video).is_file() or not (directory / video).stat().st_size:
            raise ValueError(f"Missing video for {directory} {key}")
    return data


def _paired(reference, candidate):
    rows = list(paired_rows(reference, candidate))
    if len(rows) != 10 or any(a["task_id"] != candidate[k]["task_id"] for k, a in reference.items()):
        raise ValueError("Task IDs differ between runs")
    return rows


def _validation(root, runs, suite, seed):
    scores = {}
    reference = None
    for h in HORIZONS:
        data = _load(root, runs, suite, seed, f"fixed_h{h}", "val")
        if reference is None:
            reference = data
        _paired(reference, data)
        scores[h] = sum(int(row["success"]) for row in data.values())
    return scores, reference


def validation(root, runs, suite, seed):
    return _validation(root, runs, suite, seed)[0]


def _interval(delta):
    # Same reset IDs across training seeds, as in the original 15k E2 analysis.
    rng = np.random.default_rng(20261221)
    samples = np.empty(20000)
    for start in range(0, len(samples), 500):
        idx = rng.integers(len(delta), size=(500, len(delta)))
        mean = delta[idx].mean(axis=1)
        resets = rng.integers(40, size=mean.shape)
        samples[start:start+500] = 100*np.take_along_axis(mean, resets, axis=2).mean(axis=(1, 2))
    return np.percentile(samples, [2.5, 97.5]).round(4).tolist()


def summarize(base, suite, steps):
    if suite not in EXTRA_LIBERO or steps not in (5000, 15000):
        raise ValueError("Unknown extra LIBERO protocol")
    tag, seeds = ("paper-5k-1b7e827", [44]) if steps == 5000 else ("paper-15k-extra", [42, 43])
    root, runs = base / "evaluations" / tag, base / "Checkpoints" / tag
    choices, tasks, episodes, blocks = {}, [], [], []
    reference = val_reference = None
    for seed in seeds:
        scores, val = _validation(root, runs, suite, seed)
        if val_reference is None:
            val_reference = val
        else:
            _paired(val_reference, val)
        h = max(scores, key=scores.get)
        plan = json.loads((root / f"{suite}_s{seed}_selection.json").read_text())
        expected = dict(suite=suite, training_seed=seed, max_train_steps=steps, evaluation_seed=7,
                        test_reset_ids=list(range(10, 50)), selected_h=h,
                        validation_successes={str(k): v for k, v in scores.items()})
        if plan != expected:
            raise ValueError(f"Selection differs from validation for {suite} seed {seed}")
        choices[seed] = dict(validation_successes=scores, best_h=h)
        variants = (f"fixed_h{h}", "endpoint", "full")
        fixed, endpoint, full = data = [_load(root, runs, suite, seed, v, "test") for v in variants]
        if {(r["task_id"], k[2]) for k, r in val.items()} != {(r["task_id"], k[2]) for k, r in fixed.items()}:
            raise ValueError("Task IDs or descriptions changed between validation and test")
        if reference is None:
            reference = fixed
        _paired(reference, fixed)
        rows = _paired(fixed, endpoint)
        with (root / f"{suite}_s{seed}_paired.csv").open() as fp:
            if list(csv.DictReader(fp)) != [{k: str(v) for k, v in row.items()} for row in rows]:
                raise ValueError(f"Inconsistent paired CSV for {suite} seed {seed}")
        for row, other in zip(rows, _paired(fixed, full)):
            tasks.append(dict(train_seed=seed, horizon=h, **row, full_successes=other["endpoint_successes"],
                              full_minus_fixed_pp=other["delta_pp"]))
        block = []
        for key in sorted(fixed):
            record = fixed[key]
            entry = dict(suite=suite, train_seed=seed, horizon=h, task_id=record["task_id"],
                         task=key[2], eval_seed=key[3], reset=key[4], initial_state_sha256=record["initial_state_sha256"])
            outcomes = []
            for label, variant, group in zip(("fixed", "endpoint", "full"), variants, data):
                entry[label+"_success"] = int(group[key]["success"])
                entry[label+"_video"] = f"{suite}_{variant}_s{seed}/test/" + group[key]["video"]
                outcomes.append(entry[label+"_success"])
            episodes.append(entry)
            block.append(outcomes)
        blocks.append(block)

    x = np.array(blocks).reshape(len(seeds), 10, 40, 3)
    result = dict(suite=suite, training_seeds=seeds, max_train_steps=steps, evaluation_seed=7,
                  paired_trials=len(episodes), validation=choices, provisional=True,
                  bootstrap_samples=20000, bootstrap_seed=20261221,
                  method="Equal task weights. Resample training seeds and paired resets within task. "
                         "A single seed only measures reset uncertainty.")
    for i, label in enumerate(("fixed", "endpoint", "full")):
        result[label+"_successes"] = int(x[..., i].sum())
        result[label+"_pct"] = round(float(100*x[..., i].mean()), 4)
    for a, b, label in ((1, 0, "endpoint_minus_fixed"), (2, 0, "full_minus_fixed"), (2, 1, "full_minus_endpoint")):
        d = x[..., a] - x[..., b]
        result[label] = dict(delta_pp=round(float(100*d.mean()), 4), ci95_pp=_interval(d),
                             wins=int((d == 1).sum()), losses=int((d == -1).sum()))
    folder = root / "e2-paired"
    folder.mkdir(exist_ok=True)
    stem = folder / (suite + "-" + "-".join(map(str, seeds)))
    write_csv(stem.with_suffix(".csv"), tasks)
    write_csv(stem.with_suffix(".episodes.csv"), episodes)
    tmp = stem.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(stem.with_suffix(".json"))
    print(stem.with_suffix(".json"), flush=True)
    return result
