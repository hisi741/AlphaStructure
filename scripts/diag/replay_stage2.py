"""Replay the greedy episode of a trained stage 2 policy and print the cost after every move."""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from alphastructure import core  # noqa: E402
from alphastructure.ppo import ActorCritic, BestTracker, make_env  # noqa: E402
from alphastructure.problems import make_problem  # noqa: E402

run, alpha = sys.argv[1], float(sys.argv[2])
cfg = json.load(open(run + "/config.json"))
B = make_problem(cfg["problem"], cfg["n"])
env = make_env(B, 1, (alpha,), cfg["max_steps"], "cpu", cfg["allow_stop"], 0, cfg["mem"], cfg["lam"])
tracker = BestTracker(env) if cfg.get("reward_mode", "final") == "best" else None
model = ActorCritic(env.obs_int_dim, env.obs_float_dim + (1 if tracker else 0), env.n_actions,
                    tuple(cfg["hidden"]), cfg["lookahead"])
model.load_state_dict(torch.load(run + "/model.pt", map_location="cpu"))
print(f"{run}  alpha {alpha}  start cost {env.cost.item():.4f}")
for t in range(cfg["max_steps"]):
    of = env.obs_float() if tracker is None else tracker.obs(env)
    a, _, _ = model.act(env.obs_int(), of, env.mask, env.dcost, greedy=True)
    dec = core.decode_action(a.item(), env.M)
    _, d = env.step(a)
    c = (env.last_final_cost if d.item() else env.cost).item()
    if tracker is not None:
        tracker.update(env, d)
    if dec is None:
        print(f"  move {t + 1}: STOP")
    else:
        i, j, k = dec
        print(f"  move {t + 1}: y{i + 1} <- y{i + 1} {'+' if k > 0 else '-'} y{j + 1}   cost {c:.4f}")
    if d.item():
        break
