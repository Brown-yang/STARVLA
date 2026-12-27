"""Controlled ablations of the seed-42 matched paper recipe."""

import json
import sys
from pathlib import Path

from examples.StageNormalizedVLA.experiments import train_paper as paper

D = Path(__file__).resolve().parent
P = D.parents[2]
base = paper.recipe
suite, variant = sys.argv[1:3]
if suite not in ("libero_goal", "libero_10") or variant not in (
    "uniform",
    "coarse",
    "neither",
    "reward_only",
    "prox_only",
):
    raise SystemExit("Unknown ablation")
source = variant in ("uniform", "coarse")
ref = "endpoint" if source else "full"
root = P / "Checkpoints/paper-15k-1b7e827"
reference = json.loads((root / f"{suite}_{ref}_s42/paper_recipe.json").read_text())


def matched(args):
    config, out, opts = base(args)
    name = f"{suite}_{variant}_s42"
    out = out.parent / name
    opts["run_id"] = name
    if not source:
        opts["framework.stage_flow_optimization.reward_weighting"] = variant == "reward_only"
        opts["framework.stage_flow_optimization.proximal_weight"] = 0.05 if variant == "prox_only" else 0.0
    changed = {"run_id", "run_root_dir", "trainer.is_resume", "num_processes"}
    if source:
        changed.add("datasets.vla_data.stage_annotations.path")
    else:
        changed.update(
            ["framework.stage_flow_optimization.reward_weighting", "framework.stage_flow_optimization.proximal_weight"]
        )
    # Worktrees can refer to the same VLM through different local symlinks.
    vlm = "framework.qwenvl.base_vlm"
    if reference[vlm] != opts[vlm] and Path(opts[vlm]).samefile(reference[vlm]):
        opts[vlm] = reference[vlm]
    diff = {
        k: (reference.get(k), opts.get(k))
        for k in set(opts) | set(reference)
        if k not in changed and reference.get(k) != opts.get(k)
    }
    if diff:
        raise ValueError(diff)
    return config, out, opts


paper.recipe = matched
args = sys.argv[3:]
if any(k not in ["--resume", "--print-command", "--check-assets"] for k in args):
    raise ValueError(args)
sys.argv = [
    sys.argv[0],
    suite,
    ref,
    "--seed",
    "42",
    "--steps",
    "15000",
    "--batch-size",
    "4",
    "--num-processes",
    "1",
    "--run-root",
    str(P / "Checkpoints/e4-15k"),
    "--bc-checkpoint",
    str(root / f"{suite}_bc_s42/final_model/pytorch_model.pt"),
    "--vlm",
    str(P / "Pretrained_models/Qwen2.5-VL-3B-Instruct"),
    "--data-root",
    str(P / "Datasets/LEROBOT_LIBERO_DATA"),
]
if source:
    sys.argv.extend(["--annotations", str(D / f"{suite}-{variant}.jsonl")])
sys.argv.extend(args)
paper.main()
