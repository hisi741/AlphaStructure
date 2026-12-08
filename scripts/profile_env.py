"""Time the pieces of one training iteration (rollout step, policy forward, PPO update)."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from alphastructure.ppo import ActorCritic  # noqa: E402
from alphastructure.problems import make_problem  # noqa: E402
from alphastructure.vec_env import VecAlphaStructure  # noqa: E402


def timeit(fn, reps):
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / reps * 1e3


for n, E in [(8, 4096), (16, 4096), (16, 8192), (32, 2048), (32, 4096)]:
    env = VecAlphaStructure(make_problem("range_sum", n), E, alpha_grid=(0.1, 0.5, 0.9), device="cuda")
    model = ActorCritic(env.obs_int_dim, env.obs_float_dim, env.n_actions).cuda()
    state = {}

    def act():
        state["a"] = model.act(env.obs_int(), env.obs_float(), env.mask)[0]

    act()
    t_act = timeit(act, 30)
    t_step = timeit(lambda: env.step(state["a"]), 30)
    t_refresh = timeit(env._refresh, 30)
    t_arch = timeit(lambda: env._update_archive(env.nnzA, env.nnzQ), 30)
    print(f"n {n} E {E}: act {t_act:.2f} ms  step {t_step:.2f} ms (refresh {t_refresh:.2f}, archive {t_arch:.2f})"
          f"  -> rollout {E / (t_act + t_step) * 1e3:.0f} steps/s", flush=True)
