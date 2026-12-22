"""Run the paper's matched Qwen2.5 experiments. --print-command needs only Python."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "examples/StageNormalizedVLA/train_files"
EXTRA_LIBERO = ("libero_spatial", "libero_object")
HORIZONS = (4, 8, 16, 32)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=["libero_goal", "libero_10", *EXTRA_LIBERO, "rlbench_contact_rich"])
    p.add_argument("variant", choices=["bc", "fixed", "endpoint", "full", "reward_only", "prox_only"])
    p.add_argument("--bc-checkpoint", type=Path, help="Shared frozen-VLM, same-embodiment BC initialization")
    p.add_argument("--vlm", default=str(ROOT / "playground/Pretrained_models/Qwen2.5-VL-3B-Instruct"))
    p.add_argument("--annotations", default="meta/stage_annotations.jsonl",
                   help="Relative to each dataset, or an absolute canonical multi-dataset JSONL")
    p.add_argument("--data-root", type=Path)
    p.add_argument("--run-root", type=Path, default=Path("playground/Checkpoints/paper"))
    p.add_argument("--horizon", type=int, choices=HORIZONS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--save-interval", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-processes", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    inspection = p.add_mutually_exclusive_group()
    inspection.add_argument("--print-command", action="store_true")
    inspection.add_argument("--check-assets", action="store_true",
                            help="Check this recipe against local weights, datasets and annotations, then exit")
    return p


def recipe(args):
    rlbench = args.suite == "rlbench_contact_rich"
    fixed = args.variant == "fixed"
    bc = args.variant == "bc"
    flow = args.variant in {"full", "reward_only", "prox_only"}
    if args.horizon is not None and not fixed:
        raise ValueError("--horizon applies only to the fixed predictor")
    if not bc and args.bc_checkpoint is None:
        raise ValueError("Supply the suite's shared --bc-checkpoint")
    if bc and args.bc_checkpoint:
        raise ValueError("The bc run initializes from --vlm; supply --bc-checkpoint to the comparison runs")
    if args.seed < 0:
        raise ValueError("Specify a non-negative seed")
    if min(args.steps, args.save_interval, args.batch_size, args.num_processes) < 1:
        raise ValueError("Steps, save interval, batch size and process count must be positive")
    h = args.horizon or 8
    config = CONFIGS / ("starvla_stage_gr00t_rlbench.yaml" if rlbench
                        else "starvla_stage_gr00t_libero_qwen25_published_bc.yaml")
    name = f"{args.suite}_{args.variant}" + (f"_h{h}" if fixed else "") + f"_s{args.seed}"
    root = args.run_root.resolve()
    opts = {
        "run_id": name, "run_root_dir": str(root), "seed": args.seed,
        "framework.name": "QwenGR00T" if bc else "QwenStageGR00T",
        "framework.qwenvl.base_vlm": args.vlm, "framework.qwenvl.vl_hidden_dim": 2048,
        "framework.action_model.diffusion_model_cfg.cross_attention_dim": 2048,
        "framework.stage_world_model.target_mode": "fixed_horizon" if fixed else "stage_completion",
        "framework.stage_world_model.use_stage_condition": True,
        "framework.stage_world_model.use_stage_tracker": True,
        "framework.stage_world_model.stage_tracker_loss_weight": 0.05,
        "framework.stage_world_model.dynamics_loss_weight": 0.1 if flow else 0.0,
        "framework.stage_flow_optimization.enabled": flow,
        "framework.stage_flow_optimization.reward_weighting": args.variant != "prox_only",
        "framework.stage_flow_optimization.proximal_weight": 0.0 if args.variant == "reward_only" else 0.05,
        "datasets.vla_data.data_mix": args.suite, "datasets.vla_data.sampling_seed": args.seed,
        "datasets.vla_data.per_device_batch_size": args.batch_size,
        "datasets.vla_data.stage_annotations.path": None if bc else args.annotations,
        "datasets.vla_data.stage_annotations.include_stage_end_image": not bc and not fixed,
        "datasets.vla_data.fixed_horizon_target.include_target_image": fixed or flow,
        "datasets.vla_data.fixed_horizon_target.horizon": h,
        "datasets.vla_data.matched_target_max_horizon": 0 if bc else max(HORIZONS),
        "trainer.pretrained_checkpoint": str(args.bc_checkpoint.resolve()) if args.bc_checkpoint else None,
        "trainer.reload_modules": "action_model" if args.bc_checkpoint else None,
        "trainer.require_all_modules": bool(args.bc_checkpoint),
        "trainer.freeze_modules": "qwen_vl_interface", "trainer.is_resume": args.resume,
        "trainer.max_train_steps": args.steps, "trainer.save_interval": args.save_interval,
        "trainer.save_final_checkpoint": True,
    }
    if bc:
        opts["datasets.vla_data.stage_history.offsets"] = []
    if args.data_root:
        opts["datasets.vla_data.data_root_dir"] = str(args.data_root.resolve())
    return config, root / name, opts


def main():
    p = parser()
    args = p.parse_args()
    try:
        config, out, opts = recipe(args)
    except ValueError as exc:
        p.error(str(exc))
    if args.check_assets:
        sys.path.insert(0, str(ROOT))
        from examples.StageNormalizedVLA.experiments.check_runtime_assets import check_assets
        report = check_assets(config, overrides=opts, bc_checkpoint=args.bc_checkpoint,
                              require_complete_annotations=args.suite in EXTRA_LIBERO and args.variant != "bc",
                              require_spf=opts["framework.stage_flow_optimization.enabled"])
        if args.bc_checkpoint and not args.bc_checkpoint.is_file():
            report["ok"] = False
            report["errors"].append(f"Missing shared BC checkpoint: {args.bc_checkpoint}")
        print(json.dumps(report, indent=2))
        sys.exit(0 if report["ok"] else 1)
    command = [sys.executable, "-m", "accelerate.commands.launch", "--num_processes",
               str(args.num_processes), "--num_machines", "1", "--mixed_precision", "no",
               "--dynamo_backend", "no"]
    if args.num_processes > 1:
        command.append("--multi_gpu")
    command.extend(["-m", "starVLA.training.train_starvla", "--config_yaml", str(config)])
    # Emit OmegaConf dotlist values with explicit scalar types, including paths with spaces.
    command.extend(f"--{key}={json.dumps(value)}" for key, value in opts.items())
    print(shlex.join(command), flush=True)
    if args.print_command:
        return
    if args.bc_checkpoint and not args.bc_checkpoint.is_file():
        p.error(f"Missing checkpoint: {args.bc_checkpoint}")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".paper-train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = out / "paper_recipe.json"
        contract = {k: v for k, v in opts.items() if k != "trainer.is_resume"}
        contract["num_processes"] = args.num_processes
        if manifest.exists():
            if not args.resume or json.loads(manifest.read_text()) != contract:
                p.error("Run directory already contains a different or unrequested run. Use --resume with the original recipe or a new --run-root.")
        else:
            if any(item != Path(lock.name) for item in out.iterdir()):
                p.error(f"Existing directory contains unrelated artifacts: {out}")
            temp = manifest.with_suffix(".tmp")
            temp.write_text(json.dumps(contract, indent=2) + "\n")
            temp.replace(manifest)
        env = dict(os.environ)
        env.setdefault("WANDB_MODE", "disabled")
        subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
