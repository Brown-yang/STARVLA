import hashlib
import random
import sys
from pathlib import Path

import h5py
import mujoco
import numpy as np
from libero.libero.envs.env_wrapper import ControlEnv

D = Path(__file__).resolve().parent
P = D.parents[2]
rng = np.random.default_rng(42)
task = sys.argv[3]
D = D / task
D.mkdir(exist_ok=True)
f = h5py.File(P / f"Datasets/LIBERO_OFFICIAL/libero_goal/{task}_demo.hdf5", "r")
path = P / f"ThirdParty/LIBERO/libero/libero/bddl_files/libero_goal/{task}.bddl"
env = ControlEnv(
    bddl_file_name=str(path),
    use_camera_obs=False,
    has_renderer=False,
    has_offscreen_renderer=False,
    hard_reset=False,
    camera_names=[],
)
env.seed(42)
env.reset()
sim = env.sim
print("sim", sim.get_state().flatten().shape, sim.model.nq, flush=True)
renderer = mujoco.Renderer(sim.model._model, height=256, width=256)


def frame():
    images = []
    for camera in ["agentview", "robot0_eye_in_hand"]:
        renderer.update_scene(sim.data._data, camera=camera)
        # mujoco.Renderer already flips the OpenGL vertical axis.
        images.append(renderer.render()[:, ::-1].copy())
    return np.stack(images)


def restore(state, actions):
    random.seed(42)
    np.random.seed(42)
    env.seed(42)
    env.reset()
    sim.data.qacc_warmstart[:] = 0
    sim.data.ctrl[:] = 0
    env.set_init_state(state.copy())
    robot = env.robots[0]
    grip = np.zeros(2)
    for a in actions:
        grip = np.clip(grip + np.array([-1.0, 1.0]) * robot.gripper.speed * np.sign(a[-1]), -1, 1)
    robot.gripper.current_action = grip
    robot.controller.update(force=True)
    robot.controller.reset_goal()
    actual = env.get_sim_state()
    if not np.array_equal(actual, state):
        raise ValueError(np.max(abs(actual - state)))
    return hashlib.sha256(actual.tobytes()).hexdigest()


def run(idx, offset):
    dest = D / f"probe-{idx:02d}-{offset:02d}.npz"
    if dest.exists():
        return
    g = f[f"data/demo_{idx}"]
    actions = g["actions"][:]
    states = g["states"][:]
    t = len(actions) - offset
    expert = actions[t : t + 8].copy()
    if expert.shape != (8, 7):
        raise ValueError(expert.shape)
    blocks = [expert.copy() for _ in range(8)]
    blocks[1][:, :6] = 0
    blocks[2][:, :3] *= -1
    for a, scale in zip(blocks[3:], [0.25, 0.5, 0.75, 1.25, 1.5]):
        a[:, :3] = np.clip(a[:, :3] * scale, -1, 1)
    initial = []
    ends = []
    observed = []
    flags = []
    for k in [0, 1, 2, 3, 4, 5, 6, 7, 0]:
        initial.append(restore(states[t], actions[:t]))
        if env.check_success():
            print("already solved", idx, t, flush=True)
            return
        if not ends:
            hist = []
            for step in (t - 4, t - 2, t):
                restore(states[step], actions[:step])
                hist.append(frame())
        reached = False
        for a in blocks[k]:
            _, _, done, _ = env.step(a.tolist())
            reached |= bool(env.check_success())
        ends.append(env.get_sim_state().copy())
        flags.append(reached)
        observed.append(frame())
    drift = float(abs(ends[-1] - ends[0]).max())
    pixel_drift = int(np.max(abs(observed[-1].astype(int) - observed[0])))
    print("trial", idx, t, offset, "success", list(map(int, flags)), "drift", drift, pixel_drift, flush=True)
    assert len(set(initial)) == 1 and drift < 1e-7 and flags[-1] == flags[0] and pixel_drift <= 1
    assert np.min(np.std(np.array(hist), axis=(2, 3, 4))) > 1
    np.savez_compressed(
        D / "temp.npz",
        task=task.replace("_", " "),
        demo=idx,
        t=t,
        offset=offset,
        initial_hash=initial[0],
        actions=blocks,
        success=flags[:8],
        history=hist,
        after=observed[:8],
        drift=drift,
        pixel_drift=pixel_drift,
    )
    (D / "temp.npz").replace(dest)


try:
    for idx in range(int(sys.argv[1]), int(sys.argv[2])):
        for offset in [8, 12, 16]:
            run(idx, offset)
finally:
    renderer = None
    env.close()
    f.close()
