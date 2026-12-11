"""Episode-local RNG control for restart-stable LIBERO evaluation."""

import random

import numpy as np


def seed_episode(env, seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    env.seed(seed)
