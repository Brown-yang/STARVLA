"""CPU-only regressions. All outcomes and checkpoints here are test fixtures."""
import ast
import csv
import json
from pathlib import Path
import subprocess

import pytest

from examples.StageNormalizedVLA.experiments import train_paper as train
from examples.StageNormalizedVLA.experiments.compare_rollouts import load_episodes, paired_rows
from examples.StageNormalizedVLA.scripts.paper_reproduction import libero_extra as extra
from examples.StageNormalizedVLA.scripts.paper_reproduction.prepare_libero import prepare

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "examples/StageNormalizedVLA/scripts/paper_reproduction/queue.sh"


def test_queue_filter_isolation():
    def plan(*opts):
        return subprocess.check_output(["bash", QUEUE, "--dry-run", *opts], text=True).splitlines()
    assert plan("libero_object") == ["libero_object seed=44 steps=5000"]
    assert plan("--15k") == [f"{s} seed={n} steps=15000" for s in train.EXTRA_LIBERO for n in (42, 43)]
    for suite in train.EXTRA_LIBERO:
        assert f"{suite} seed=44 steps=5000" in plan()
    assert plan("libero_goal") == ["libero_goal seed=44 steps=5000"]
    with pytest.raises(subprocess.CalledProcessError):
        plan("--15k", "libero_goal")
    with pytest.raises(subprocess.CalledProcessError):
        plan("libero_spatila")


@pytest.mark.parametrize("suite", train.EXTRA_LIBERO)
def test_standalone_mix_and_cameras(tmp_path, suite):
    # Read the literal registration without loading GPU dataset dependencies.
    tree = ast.parse((ROOT / "examples/LIBERO/train_files/data_registry/data_config.py").read_text())
    mixtures = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                    and n.targets[0].id == "DATASET_NAMED_MIXTURES")
    name = f"{suite}_no_noops_1.0.0_lerobot"
    assert mixtures[suite] == [(name, 1.0, "libero_franka")]
    ds = tmp_path / name
    meta = ds / "meta"
    meta.mkdir(parents=True)
    info = dict(total_tasks=10, total_frames=90, total_episodes=1, chunks_size=1000,
                data_path="episode_{episode_index}.parquet", video_path="{video_key}.mp4")
    (meta / "info.json").write_text(json.dumps(info))
    (meta / "episodes.jsonl").write_text(json.dumps(dict(episode_index=0, length=90)))
    (ds / "episode_0.parquet").write_bytes(b"sample")
    (ds / "observation.images.image.mp4").write_bytes(b"sample")
    with pytest.raises(FileNotFoundError, match="wrist"):
        prepare(tmp_path, suite)
    (ds / "observation.images.wrist_image.mp4").write_bytes(b"sample")
    prepare(tmp_path, suite)
    assert (meta / "modality.json").is_file()


def cohort(base, suite, steps, seed):
    tag = "paper-5k-1b7e827" if steps == 5000 else "paper-15k-extra"
    root, runs = base/"evaluations"/tag, base/"Checkpoints"/tag
    bc = runs / f"{suite}_bc_s{seed}/final_model/pytorch_model.pt"

    def run(variant, split, h=None):
        flags = [suite, variant, "--bc-checkpoint", str(bc), "--seed", str(seed),
                 "--steps", str(steps), "--run-root", str(runs)]
        if h is not None:
            flags.extend(["--horizon", str(h)])
        _, folder, opts = train.recipe(train.parser().parse_args(flags))
        folder.mkdir(parents=True, exist_ok=True)
        (folder/"paper_recipe.json").write_text(json.dumps(opts))
        d = root/folder.name/split
        d.mkdir(parents=True)
        resets = range(10) if split == "val" else range(10, 50)
        with (d/"episode_results.jsonl").open("w") as fp:
            for t in range(10):
                for i in resets:
                    limit = (3 if h in (8, 16) else 1) if split == "val" else {
                        "fixed": 11, "endpoint": 12, "full": 13}[variant]
                    row = dict(event="episode_result", benchmark="libero", task_suite=suite, seed=7,
                               checkpoint=str(folder/"final_model/pytorch_model.pt"), task_id=t,
                               task=f"task {t}", episode_index=i, success=i < limit,
                               video=f"{t}_{i}.mp4", initial_state_sha256=f"{t}:{i}")
                    (d/row["video"]).write_bytes(b"mock")
                    fp.write(json.dumps(row)+"\n")
        return d

    for h in train.HORIZONS:
        run("fixed", "val", h)
    scores = extra.validation(root, runs, suite, seed)
    assert max(scores, key=scores.get) == 8
    plan = dict(suite=suite, training_seed=seed, evaluation_seed=7, max_train_steps=steps,
                test_reset_ids=list(range(10, 50)), selected_h=8, validation_successes=scores)
    (root/f"{suite}_s{seed}_selection.json").write_text(json.dumps(plan))
    fixed = load_episodes(run("fixed", "test", 8))
    endpoint = load_episodes(run("endpoint", "test"))
    extra.write_csv(root/f"{suite}_s{seed}_paired.csv", list(paired_rows(fixed, endpoint)))
    return run("full", "test")/"episode_results.jsonl"


@pytest.mark.parametrize("suite,steps,seeds", [("libero_spatial", 5000, [44]), ("libero_object", 15000, [42, 43])])
def test_summary_requires_complete_matching_cohorts(tmp_path, suite, steps, seeds):
    for seed in seeds:
        path = cohort(tmp_path, suite, steps, seed)
    result = extra.summarize(tmp_path, suite, steps)
    assert result["paired_trials"] == 400 * len(seeds)
    assert result["full_minus_endpoint"]["delta_pp"] == 2.5
    assert result["endpoint_minus_fixed"]["delta_pp"] == 2.5
    assert result["full_minus_fixed"]["delta_pp"] == 5
    evidence = next(tmp_path.rglob("*.episodes.csv"))
    with evidence.open() as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 400 * len(seeds) and "_full_s" in rows[0]["full_video"]
    lines = path.read_text().splitlines()
    first = json.loads(lines[0])
    for field, bad in [("initial_state_sha256", "wrong"), ("task_suite", "libero_goal"),
                       ("episode_index", 0), ("seed", 42), ("video", "0_11.mp4"), ("checkpoint", "other.pt")]:
        path.write_text("\n".join([json.dumps({**first, field: bad}), *lines[1:]]))
        with pytest.raises(ValueError):
            extra.summarize(tmp_path, suite, steps)
    path.write_text("\n".join(lines[:-1]))
    with pytest.raises(ValueError, match="Incomplete task/reset"):
        extra.summarize(tmp_path, suite, steps)
    path.write_text("\n".join(lines))
    recipe = tmp_path / "Checkpoints" / path.parents[2].name / path.parents[1].name / "paper_recipe.json"
    recipe.write_text(json.dumps({**json.loads(recipe.read_text()), "framework.stage_flow_optimization.proximal_weight": 0.0}))
    with pytest.raises(ValueError, match="proximal_weight"):
        extra.summarize(tmp_path, suite, steps)
