"""Paired RLBench rollout client for an absolute 8-D Panda StarVLA checkpoint."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import random
import zlib

import numpy as np


TASK_NAMES = ("plug_charger_in_power_supply", "stack_blocks", "pick_and_lift")


def absolute_action(vector):
    """RLBench expects world xyz, a unit xyzw quaternion, and a discrete gripper."""
    action = np.array(vector, dtype=np.float64, copy=True)
    if action.shape != (8,):
        raise ValueError(f"RLBench needs an absolute 8-D action; received shape {action.shape}")
    if not np.isfinite(action).all():
        raise ValueError("Non-finite policy action")
    norm = np.linalg.norm(action[3:7])
    if norm < 1e-8:
        raise ValueError("Policy returned an undefined quaternion")
    action[3:7] /= norm
    action[7] = float(action[7] > 0.5)
    return action


def make_env(resolution):
    from pyrep.const import RenderMode
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaIK
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.environment import Environment
    from rlbench.observation_config import ObservationConfig

    obs = ObservationConfig()
    obs.set_all(False)
    for camera in (obs.front_camera, obs.wrist_camera):
        camera.render_mode = RenderMode.OPENGL3
        camera.rgb = True
        camera.image_size = (resolution, resolution)
    # Retain proprioception for reset verification only. The policy takes RGB + instruction.
    obs.gripper_pose = obs.gripper_open = obs.joint_positions = True
    return Environment(MoveArmThenGripper(EndEffectorPoseViaIK(absolute_mode=True), Discrete()),
                       obs_config=obs, headless=True, shaped_rewards=False)


def episode_seed(seed, name, episode):
    return int(np.random.SeedSequence([seed, zlib.crc32(name.encode()), episode]).generate_state(1)[0])


def snapshot(frame):
    return np.ascontiguousarray(np.concatenate((frame.front_rgb, frame.wrist_rgb), axis=1))


def rollout(task, policy, name, index, args, writer, invalid_action_error):
    seed = episode_seed(args.seed, name, index)
    random.seed(seed)
    np.random.seed(seed)
    variation = index % task.variation_count()
    task.set_variation(variation)
    descriptions, obs = task.reset()
    instruction = descriptions[0]
    policy.reset(task_description=instruction)
    for view in (obs.front_rgb, obs.wrist_rgb):
        if view is None or view.ndim != 3 or view.shape[-1] != 3 or np.ptp(view) == 0:
            raise RuntimeError("Missing or blank RGB at reset. Check the X display and OpenGL renderer.")
    digest = hashlib.sha256(snapshot(obs).tobytes()).hexdigest()
    trace = []
    if writer is not None:
        writer.append_data(snapshot(obs))
    steps = 0
    success = False
    reason = "timeout"
    for step in range(args.max_steps):
        prediction = policy.step({"image": [obs.front_rgb, obs.wrist_rgb], "lang": instruction}, step)
        if prediction["inference_refreshed"]:
            diagnostics = prediction["policy_diagnostics"]
            record = {"step_index": step, "inference_latency_ms": prediction["inference_latency_ms"]}
            if "predicted_stage_id" in diagnostics:
                record["predicted_stage_id"] = int(np.asarray(diagnostics["predicted_stage_id"]).item())
            trace.append(record)
        action = absolute_action(prediction["action_vector"])
        try:
            obs, reward, done = task.step(action)
        except invalid_action_error:
            reason = "invalid_sim_action"
            break
        steps += 1
        if writer is not None:
            writer.append_data(snapshot(obs))
        success = bool(reward > 0)
        if success or done:
            reason = "success" if success else "terminated"
            break
    return dict(event="episode_result", benchmark="rlbench", task=name, episode_index=index,
                variation=variation, seed=args.seed, reset_seed=seed, initial_state_sha256=digest,
                instruction=instruction, success=success, stop_reason=reason, steps=steps,
                stage_predictions=trace)


def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n")
    temp.replace(path)


def evaluate(args, env_factory, policy, task_classes, invalid_action_error):
    import imageio.v2 as imageio
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    settings = {"checkpoint": policy.client.get_server_metadata()["ckpt_path"], "seed": args.seed,
                "max_steps": args.max_steps, "resolution": args.resolution, "videos": args.videos,
                "renderer": "opengl3",
                "protocol_version": 2, "reset_mode": "fresh_environment",
                "controller": "absolute_world_pose_ik", "notes": "front and wrist RGB"}
    with (out / ".eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = out / "evaluation.json"
        if manifest.exists() and json.loads(manifest.read_text()) != settings:
            raise ValueError(f"Different checkpoint or protocol in {out}; choose another --output")
        write_json(manifest, settings)
        summaries = []
        for name in args.tasks:
            rows = []
            for index in range(args.start_episode, args.start_episode + args.episodes):
                stem = f"{name}_{index:04d}"
                record = out / (stem + ".json")
                video = out / (stem + ".mp4")
                if record.exists() and (not args.videos or video.is_file()):
                    rows.append(json.loads(record.read_text()))
                    continue
                temp_video = out / (stem + ".partial.mp4")
                # Simulator history can change the next reset even with identical RNG seeds.
                seed = episode_seed(args.seed, name, index)
                random.seed(seed)
                np.random.seed(seed)
                env = env_factory(args.resolution)
                env.launch()
                try:
                    task = env.get_task(task_classes[name])
                    writer = imageio.get_writer(temp_video, fps=10, macro_block_size=1) if args.videos else None
                    try:
                        row = rollout(task, policy, name, index, args, writer, invalid_action_error)
                    finally:
                        if writer is not None:
                            writer.close()
                finally:
                    env.shutdown()
                if args.videos:
                    temp_video.replace(video)
                row.update(checkpoint=settings["checkpoint"], video=video.name if args.videos else None)
                write_json(record, row)
                rows.append(row)
                print(f"{name} reset {index}: {row['stop_reason']}", flush=True)
            successes = sum(row["success"] for row in rows)
            summaries.append(dict(event="task_summary", benchmark="rlbench", task=name,
                                  checkpoint=settings["checkpoint"], seed=args.seed, successes=successes,
                                  eval_episodes=len(rows), success_rate=successes / len(rows)))
        write_json(out / "task_results.json", summaries)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=6712)
    p.add_argument("--tasks", nargs="+", choices=TASK_NAMES, default=list(TASK_NAMES[:2]))
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--start-episode", type=int, default=0)
    p.add_argument("--episodes", type=int, default=20, help="Reset IDs per task")
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--resolution", type=int, default=224)
    p.add_argument("--videos", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()
    if min(args.start_episode, args.seed) < 0 or min(args.episodes, args.max_steps, args.resolution) < 1:
        p.error("Invalid seed, reset range, resolution or step budget")
    from rlbench.backend.exceptions import InvalidActionError
    from rlbench.tasks import PickAndLift, PlugChargerInPowerSupply, StackBlocks
    from examples.LIBERO.eval_files.model2libero_interface import ModelClient

    classes = dict(zip(TASK_NAMES, (PlugChargerInPowerSupply, StackBlocks, PickAndLift)))
    policy = ModelClient(host=args.host, port=args.port, action_ensemble=False)
    try:
        if policy.client.get_server_metadata().get("action_keys") != ["action.position", "action.rotation", "action.gripper"]:
            raise ValueError("Serve the RLBench checkpoint trained with the absolute Panda EE data registry")
        evaluate(args, make_env, policy, classes, InvalidActionError)
    finally:
        policy.client.close()


if __name__ == "__main__":
    main()
