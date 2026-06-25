"""Create and reset one headless LIBERO task for evaluator preflight."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml


def _write_config(libero_home: Path, config_dir: Path) -> None:
    benchmark_root = libero_home / "libero" / "libero"
    payload = {
        "assets": str(benchmark_root / "assets"),
        "bddl_files": str(benchmark_root / "bddl_files"),
        "benchmark_root": str(benchmark_root),
        "datasets": str(libero_home / "datasets"),
        "init_states": str(benchmark_root / "init_files"),
    }
    config_dir.mkdir(parents=True, exist_ok=True)
    with open(config_dir / "config.yaml", "w") as f:
        yaml.safe_dump(payload, f)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--libero-home", required=True)
    parser.add_argument("--config-dir", required=True)
    parser.add_argument("--task-suite", default="libero_goal")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--mujoco-gl", default="egl")
    parser.add_argument("--cuda-visible-devices", default="0")
    args = parser.parse_args(argv)

    libero_home = Path(args.libero_home).resolve()
    config_dir = Path(args.config_dir).resolve()
    _write_config(libero_home, config_dir)
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    os.environ["MUJOCO_GL"] = args.mujoco_gl
    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    # HAMI's shared-cache injection is needed by training but can crash a
    # short-lived EGL simulator process in restricted containers.
    os.environ.pop("CUDA_DEVICE_MEMORY_SHARED_CACHE", None)

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[args.task_suite]()
    task = suite.get_task(args.task_id)
    task_bddl_file = (
        Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    )
    env = OffScreenRenderEnv(
        bddl_file_name=str(task_bddl_file),
        camera_heights=args.resolution,
        camera_widths=args.resolution,
    )
    try:
        env.seed(args.seed)
        observation = env.reset()
        summary = {
            "task_suite": args.task_suite,
            "num_tasks": suite.n_tasks,
            "task_id": args.task_id,
            "task": task.language,
            "observation_keys": len(observation),
            "agentview_shape": list(observation["agentview_image"].shape),
            "wrist_shape": list(observation["robot0_eye_in_hand_image"].shape),
        }
    finally:
        env.close()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
