"""Gymnasium wrapper around the reference game (single environment, CPU).

Compatible with sb3-contrib's MaskablePPO through `action_masks()`.
Training in this project uses the batched GPU version in vec_env.py, which is
tested step-by-step against this implementation.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import core
from .problems import make_problem


class AlphaStructureEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, n=4, problem="range_sum", alpha=0.5, alpha_grid=None,
                 max_steps=None, bound=1, allow_stop=True):
        super().__init__()
        self.B = make_problem(problem, n).astype(np.int64)
        self.k, self.n = self.B.shape
        self.m = self.n
        self.alpha_fixed = alpha
        self.alpha_grid = alpha_grid
        self.max_steps = max_steps or 4 * self.n
        self.bound = bound
        self.allow_stop = allow_stop
        dim = self.m * self.n + self.k * self.m + 2
        self.observation_space = spaces.Box(-float(bound), float(bound), (dim,), np.float32)
        self.action_space = spaces.Discrete(core.num_actions(self.m))

    def _obs(self):
        return np.concatenate([
            self.A.reshape(-1), self.Q.reshape(-1),
            [self.alpha, self.t / self.max_steps],
        ]).astype(np.float32)

    def action_masks(self):
        return core.action_mask(self.A, self.Q, self.bound, self.allow_stop)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "alpha" in options:
            self.alpha = float(options["alpha"])
        elif self.alpha_grid is not None:
            self.alpha = float(self.np_random.choice(self.alpha_grid))
        else:
            self.alpha = float(self.alpha_fixed)
        self.A, self.Q = core.initial_state(self.B, self.m)
        self.t = 0
        self.cost = core.cost(self.A, self.Q, self.alpha)
        self.best_cost = self.cost
        self.best_A = self.A.copy()
        return self._obs(), {"cost": self.cost}

    def step(self, action):
        decoded = core.decode_action(action, self.m)
        terminated = False
        reward = 0.0
        if decoded is None:
            if not self.allow_stop:
                raise ValueError("STOP is disabled")
            terminated = True
        else:
            i, j, k = decoded
            if not core.valid_action(self.A, self.Q, i, j, k, self.bound):
                raise ValueError(f"invalid action {decoded}")
            self.A, self.Q = core.transition(self.A, self.Q, i, j, k)
            new_cost = core.cost(self.A, self.Q, self.alpha)
            reward = self.cost - new_cost
            self.cost = new_cost
            if new_cost < self.best_cost - 1e-12:
                self.best_cost = new_cost
                self.best_A = self.A.copy()
        self.t += 1
        if self.t >= self.max_steps:
            terminated = True
        info = {"cost": self.cost, "best_cost": self.best_cost}
        return self._obs(), float(reward), terminated, False, info

    def render(self):
        return f"t={self.t} cost={self.cost:.4f}\nA=\n{self.A}\nQ=\n{self.Q}"
