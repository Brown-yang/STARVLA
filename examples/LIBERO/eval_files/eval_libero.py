import dataclasses
import hashlib
import json
import random
import logging
import math
import os
import pathlib
import time

import imageio
import numpy as np
import tqdm
import tyro
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

os.environ["TOKENIZERS_PARALLELISM"] = "false"
from examples.LIBERO.eval_files.model2libero_interface import ModelClient
from examples.LIBERO.eval_files.jsonl_utils import append_jsonl as _append_jsonl
from examples.LIBERO.eval_files.eval_seed import seed_episode

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data


def _binarize_gripper_open(open_val: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(open_val, dtype=np.float32).reshape(-1)
    v = float(arr[0])
    bin_val = 1.0 - 2.0 * (v > 0.5)
    return np.asarray([bin_val], dtype=np.float32)


@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 10093

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = (
        "libero_goal"  # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
    )
    num_steps_wait: int = 10  # Number of steps to wait for objects to stabilize i n sim
    num_trials_per_task: int = 50  # Number of rollouts per task
    start_episode: int = 0  # First official reset index (for disjoint validation/test cohorts).
    max_tasks: int = -1  # If > 0, limit the number of tasks evaluated (smoke / quick check). -1 = run all.

    #################################################################################################################
    # Utils
    #################################################################################################################
    video_out_path: str = "experiments/libero/logs"  # Path to save videos

    seed: int = 7  # Random Seed (for reproducibility)

    pretrained_path: str = ""

    # Dataset key for un-normalization. None = auto (only if model trained on a single dataset).
    unnorm_key: str | None = None

    post_process_action: bool = True

    job_name: str = "test"
    results_path: str = ""
    episode_results_path: str = ""
    stage_rollout_path: str = ""
    log_stage_goal_vectors: bool = False
    save_videos: bool = True
    use_ddim: bool = True
    num_ddim_steps: int = 10
    action_ensemble: bool = True
    action_ensemble_horizon: int = 3
    resume: bool = True


def _load_task_init_states(task_suite, task_id: int):
    """Load trusted bundled LIBERO init states under PyTorch >= 2.6."""
    import torch

    original_load = torch.load

    def load_legacy(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = load_legacy
    try:
        return task_suite.get_task_init_states(task_id)
    finally:
        torch.load = original_load


def _load_completed_episodes(path: str, args: Args) -> dict[tuple[int, int], dict]:
    if not args.resume or not path or not pathlib.Path(path).exists():
        return {}
    completed = {}
    with open(path, "r") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                # A killed rollout can leave one truncated append at EOF.  Do
                # not make the entire resumable job unrecoverable: the strict
                # final grid check will still reject any missing episode.
                logging.warning("Ignoring malformed JSONL row %s:%d: %s", path, line_number, exc)
                continue
            if (
                row.get("event") == "episode_result"
                and row.get("task_suite") == args.task_suite_name
                and int(row.get("seed", args.seed)) == args.seed
                and row.get("checkpoint", args.pretrained_path) == args.pretrained_path
            ):
                completed[(int(row["task_id"]), int(row["episode_index"]))] = row
    return completed


def eval_libero(args: Args) -> None:
    logging.info(f"Arguments: {json.dumps(dataclasses.asdict(args), indent=4)}")

    # Set random seed
    if args.start_episode < 0 or args.num_trials_per_task < 1:
        raise ValueError("Invalid reset interval")
    random.seed(args.seed)
    np.random.seed(args.seed)
    completed_episodes = _load_completed_episodes(args.episode_results_path, args)
    if args.resume and args.results_path:
        # Summaries are deterministically rebuilt below from completed and new
        # episode records, so stale/duplicate summary rows are discarded.
        pathlib.Path(args.results_path).unlink(missing_ok=True)

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    logging.info(f"Task suite: {args.task_suite_name}")

    # args.video_out_path = f"{date_base}+{args.job_name}"

    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    if args.task_suite_name == "libero_spatial":
        max_steps = 220  # longest training demo has 193 steps
    elif args.task_suite_name == "libero_object":
        max_steps = 280  # longest training demo has 254 steps
    elif args.task_suite_name == "libero_goal":
        max_steps = 300  # longest training demo has 270 steps
    elif args.task_suite_name == "libero_10":
        max_steps = 520  # longest training demo has 505 steps
    elif args.task_suite_name == "libero_90":
        max_steps = 400  # longest training demo has 373 steps
    else:
        raise ValueError(f"Unknown task suite: {args.task_suite_name}")

    client_model = ModelClient(
        host=args.host,
        port=args.port,
        unnorm_key=args.unnorm_key,
        use_ddim=args.use_ddim,
        num_ddim_steps=args.num_ddim_steps,
        action_ensemble=args.action_ensemble,
        action_ensemble_horizon=args.action_ensemble_horizon,
    )

    served = client_model.client.get_server_metadata().get("ckpt_path")
    if served and args.pretrained_path and pathlib.Path(served).resolve() != pathlib.Path(args.pretrained_path).resolve():
        raise ValueError(f"Policy server loaded {served}, expected {args.pretrained_path}")

    # Optional smoke-test cap (still useful for quick verification with -1 = full run).
    n_eval_tasks = num_tasks_in_suite if args.max_tasks <= 0 else min(args.max_tasks, num_tasks_in_suite)
    logging.info(f"Evaluating {n_eval_tasks} of {num_tasks_in_suite} tasks (max_tasks={args.max_tasks})")

    # Start evaluation
    total_episodes, total_successes = 0, 0
    for task_id in tqdm.tqdm(range(n_eval_tasks)):
        # Get task
        task = task_suite.get_task(task_id)

        # Get default LIBERO initial states
        initial_states = _load_task_init_states(task_suite, task_id)

        # Initialize LIBERO environment and task description
        env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)

        # Start episodes
        task_episodes, task_successes = 0, 0
        stop_episode = args.start_episode + args.num_trials_per_task
        if stop_episode > len(initial_states):
            raise ValueError(f"Requested reset index {stop_episode - 1}, but only {len(initial_states)} states exist")
        for episode_idx in tqdm.tqdm(range(args.start_episode, stop_episode)):
            completed = completed_episodes.get((task_id, episode_idx))
            if completed is not None:
                task_episodes += 1
                total_episodes += 1
                if bool(completed.get("success")):
                    task_successes += 1
                    total_successes += 1
                logging.info(
                    "Skipping completed task %d episode %d (success=%s)",
                    task_id,
                    episode_idx,
                    completed.get("success"),
                )
                continue
            logging.info(f"\nTask: {task_description}")

            # Reset environment
            # A stable per-episode base seed also makes resumed evaluation
            # reproduce an uninterrupted run after completed episodes are skipped.
            episode_seed = args.seed * 1_000_000 + task_id * 10_000 + episode_idx * 100
            seed_episode(env, episode_seed)
            client_model.reset(task_description=task_description, episode_seed=episode_seed)
            env.reset()

            # Set initial states
            obs = env.set_init_state(initial_states[episode_idx])

            # Setup
            t = 0
            replay_images = []
            stage_records = []
            full_actions = []
            inference_latencies_ms = []
            inference_calls = 0

            logging.info(f"Starting episode {task_episodes + 1}...")
            step = 0

            # full_actions = np.load("./debug/action.npy")

            while t < max_steps + args.num_steps_wait:
                # try:
                # IMPORTANT: Do nothing for the first few timesteps because the simulator drops objects
                # and we need to wait for them to fall
                if t < args.num_steps_wait:
                    obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                    t += 1
                    continue

                # IMPORTANT: rotate 180 degrees to match train preprocessing
                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])

                # Save preprocessed image for replay video
                if args.save_videos:
                    replay_images.append(img)

                state = np.concatenate(
                    (
                        obs["robot0_eef_pos"],
                        _quat2axisangle(obs["robot0_eef_quat"]),
                        obs["robot0_gripper_qpos"],
                    )
                )

                observation = {  #
                    "observation.primary": np.expand_dims(img, axis=0),  # (H, W, C), dtype=unit8, range(0-255)
                    "observation.wrist_image": np.expand_dims(wrist_img, axis=0),  # (H, W, C)
                    "observation.state": np.expand_dims(state, axis=0),
                    "instruction": [str(task_description)],
                }

                # align key with model API --> two images provided here --> check training
                example_dict = {
                    "image": [observation["observation.primary"][0], observation["observation.wrist_image"][0]],
                    "lang": observation["instruction"][0],
                }

                start_time = time.time()

                response = client_model.step(example=example_dict, step=step)

                end_time = time.time()
                # print(f"time: {end_time - start_time}")

                # #
                raw_action = response["raw_action"]
                if response.get("inference_refreshed"):
                    inference_calls += 1
                    latency_ms = response.get("inference_latency_ms")
                    if latency_ms is not None:
                        inference_latencies_ms.append(float(latency_ms))
                    diagnostics = response.get("policy_diagnostics", {})
                    if "predicted_stage_id" in diagnostics:
                        predicted_stage = int(
                            np.asarray(diagnostics["predicted_stage_id"]).reshape(-1)[0]
                        )
                        stage_record = {
                            "event": "stage_prediction",
                            "benchmark": "libero",
                            "task_suite": args.task_suite_name,
                            "task_id": task_id,
                            "task": task_description,
                            "trajectory_id": f"task_{task_id}_episode_{episode_idx}",
                            "episode_index": episode_idx,
                            "step_index": step,
                            "predicted_stage_id": predicted_stage,
                            "inference_latency_ms": latency_ms,
                            "checkpoint": args.pretrained_path,
                            "seed": args.seed,
                        }
                        if args.log_stage_goal_vectors:
                            if "stage_goal_latent" in diagnostics:
                                stage_record["predicted_stage_goal"] = (
                                    np.asarray(diagnostics["stage_goal_latent"], dtype=np.float32)
                                    .reshape(-1)
                                    .tolist()
                                )
                            action_chunk = response.get("policy_action_chunk")
                            if action_chunk is not None:
                                stage_record["subsequent_action_chunk"] = (
                                    np.asarray(action_chunk, dtype=np.float32).tolist()
                                )
                        stage_records.append(stage_record)

                world_vector_delta = np.asarray(raw_action.get("world_vector"), dtype=np.float32).reshape(-1)
                rotation_delta = np.asarray(raw_action.get("rotation_delta"), dtype=np.float32).reshape(-1)
                open_gripper = np.asarray(raw_action.get("open_gripper"), dtype=np.float32).reshape(-1)
                gripper = _binarize_gripper_open(open_gripper)

                if not (world_vector_delta.size == 3 and rotation_delta.size == 3 and open_gripper.size == 1):
                    logging.warning(
                        f"Unexpected action sizes: "
                        f"wv={world_vector_delta.shape}, rot={rotation_delta.shape}, grip={gripper.shape}. "
                        f"Falling back to LIBERO_DUMMY_ACTION."
                    )
                    raise ValueError(
                        f"Invalid action sizes: world_vector={world_vector_delta.shape}, "
                        f"rotation_delta={rotation_delta.shape}, gripper={gripper.shape}"
                    )
                else:
                    delta_action = np.concatenate([world_vector_delta, rotation_delta, gripper], axis=0)

                full_actions.append(delta_action)

                # __import__("ipdb").set_trace()
                # see ../robosuite/controllers/controller_factory.py
                obs, reward, done, info = env.step(delta_action.tolist())
                if done:
                    task_successes += 1
                    total_successes += 1
                    break
                t += 1
                step += 1

            task_episodes += 1
            total_episodes += 1

            # Save a replay video of the episode
            suffix = "success" if done else "failure"
            task_segment = task_description.replace(" ", "_")
            video_path = None
            if args.save_videos:
                video_path = pathlib.Path(args.video_out_path) / f"rollout_{task_segment}_episode{episode_idx}_{suffix}.mp4"
                replay_images.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
                imageio.mimwrite(
                    video_path,
                    [np.asarray(x) for x in replay_images],
                    fps=10,
                )

            for record in stage_records:
                _append_jsonl(args.stage_rollout_path, record)
            full_actions = np.stack(full_actions)
            # np.save(pathlib.Path(args.video_out_path) / f"rollout_{task_segment}_episode{episode_idx}_{suffix}.npy", full_actions)

            # print(pathlib.Path(args.video_out_path) / f"rollout_{task_segment}_episode{episode_idx}_{suffix}.mp4")
            # Log current results
            logging.info(f"Success: {done}")
            logging.info(f"# episodes completed so far: {total_episodes}")
            logging.info(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")
            _append_jsonl(
                args.episode_results_path,
                {
                    "event": "episode_result",
                    "benchmark": "libero",
                    "task_suite": args.task_suite_name,
                    "task_id": task_id,
                    "task": task_description,
                    "episode_index": episode_idx,
                    "success": bool(done),
                    "steps": len(full_actions),
                    "initial_state_sha256": hashlib.sha256(np.asarray(initial_states[episode_idx]).tobytes()).hexdigest(),
                    "video": video_path.name if video_path else None,
                    "stage_predictions": stage_records,
                    "inference_calls": inference_calls,
                    "inference_latency_ms_mean": (
                        float(np.mean(inference_latencies_ms)) if inference_latencies_ms else None
                    ),
                    "checkpoint": args.pretrained_path,
                    "seed": args.seed,
                    "episode_inference_seed_base": episode_seed,
                    "simulator_episode_seed": episode_seed,
                    "use_ddim": args.use_ddim,
                    "num_ddim_steps": args.num_ddim_steps,
                    "action_ensemble": args.action_ensemble,
                    "action_ensemble_horizon": args.action_ensemble_horizon,
                    "max_policy_steps": max_steps,
                    "stabilization_steps": args.num_steps_wait,
                    "job_name": args.job_name,
                },
            )

        env.close()
        # Log final results
        logging.info(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
        logging.info(f"Current total success rate: {float(total_successes) / float(total_episodes)}")
        _append_jsonl(
            args.results_path,
            {
                "event": "task_summary",
                "benchmark": "libero",
                "task_suite": args.task_suite_name,
                "task_id": task_id,
                "task": task_description,
                "eval_episodes": task_episodes,
                "successes": task_successes,
                "success_rate": float(task_successes) / float(task_episodes),
                "checkpoint": args.pretrained_path,
                "seed": args.seed,
                "job_name": args.job_name,
            },
        )

    logging.info(f"Total success rate: {float(total_successes) / float(total_episodes)}")
    logging.info(f"Total episodes: {total_episodes}")
    _append_jsonl(
        args.results_path,
        {
            "event": "suite_summary",
            "benchmark": "libero",
            "task_suite": args.task_suite_name,
            "eval_episodes": total_episodes,
            "successes": total_successes,
            "success_rate": float(total_successes) / float(total_episodes),
            "checkpoint": args.pretrained_path,
            "seed": args.seed,
            "use_ddim": args.use_ddim,
            "num_ddim_steps": args.num_ddim_steps,
            "action_ensemble": args.action_ensemble,
            "action_ensemble_horizon": args.action_ensemble_horizon,
            "job_name": args.job_name,
        },
    )


def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": resolution,
        "camera_widths": resolution,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def start_debugpy_once():
    import debugpy

    if getattr(start_debugpy_once, "_started", False):
        return
    debugpy.listen(("0.0.0.0", 10092))
    print("🔍 Waiting for VSCode attach on 0.0.0.0:10092 ...")
    debugpy.wait_for_client()
    start_debugpy_once._started = True


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s | %(message)s",
        datefmt="%m/%d [%H:%M:%S]",
        force=True,
    )
    if os.getenv("DEBUG", False):
        start_debugpy_once()
    tyro.cli(eval_libero)
