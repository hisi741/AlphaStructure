"""Hand-designed structures and non-learning search baselines for one problem size.

Example:  python scripts/baselines.py --n 8 --sa_steps 20000 --sa_chains 1024
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from alphastructure import core, search, structures  # noqa: E402
from alphastructure.problems import make_problem  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--problem", default="range_sum")
p.add_argument("--n", type=int, default=8)
p.add_argument("--device", default="cuda")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--random_envs", type=int, default=4096)
p.add_argument("--random_episodes", type=int, default=20)
p.add_argument("--greedy_envs", type=int, default=4096)
p.add_argument("--sa_chains", type=int, default=1024)
p.add_argument("--sa_steps", type=lambda s: int(float(s)), default=20000)
p.add_argument("--sa_temps", default="0.3:0.003,0.1:0.001,1.0:0.01")
p.add_argument("--mem", type=int, default=0, help="memory cells M (> n: redundant-memory game)")
p.add_argument("--lam", type=float, default=0.0)
p.add_argument("--objective", default="avg", choices=["avg", "worst"])
p.add_argument("--out", default="runs/baselines")
args = p.parse_args()

B = make_problem(args.problem, args.n).astype(np.int64)
K, N = B.shape
# the worst-case objective does not depend on alpha except through its small tie-breaker
alphas = [0.5] if args.objective == "worst" else [round(0.1 * i, 1) for i in range(1, 10)]
res = {"problem": args.problem, "n": N, "k": K, "args": vars(args), "known": {}, "search": {}}

for name, fn in structures.KNOWN.items():
    A = fn(N)
    try:
        Q = structures.solve_queries(A, B)
    except Exception:
        continue
    cu, cq = core.cost_terms(A, Q)
    res["known"][name] = {"cu": cu, "cq": cq, "nnzA": int(np.count_nonzero(A)), "nnzQ": int(np.count_nonzero(Q)),
                          "worst": core.worst_case(A, Q), "in_bounds": bool(np.abs(Q).max() <= 1)}
    print(f"{name:12s} update {cu:.3f} query {cq:.3f}")


def record(method, alpha, env, t0, extra=None):
    c, cu, cq, A = env.best_for_alpha(alpha)
    if red:                                                 # independent check of the result
        _, A, Q = env.best_plan_for_alpha(alpha)
        assert np.array_equal(Q.astype(np.int64) @ A.astype(np.int64), B)
        assert abs(np.count_nonzero(A) / N - cu) < 1e-9 and abs(np.count_nonzero(Q) / K - cq) < 1e-9
    elif args.objective == "worst":                         # (cu, cq) = worst update / worst query here
        Q = structures.solve_queries(A, B)
        assert core.worst_case(A, Q) == (int(cu), int(cq)) and np.abs(Q).max() <= 1
        assert abs(max(cu, cq) + env.worst_tb * core.cost(A, Q, alpha) - c) < 1e-5
    else:
        Q = structures.solve_queries(A, B)
        assert abs(core.cost(A, Q, alpha) - c) < 1e-5 and np.abs(Q).max() <= 1
    res["search"].setdefault(method, {})[f"{alpha:g}"] = {
        "cost": c, "cu": cu, "cq": cq, "steps": env.total_steps, "time": time.time() - t0,
        "A": A.tolist(), **(extra or {})}
    print(f"{method:22s} alpha {alpha:.1f} cost {c:.4f} (update {cu:.3f}, query {cq:.3f}) "
          f"steps {env.total_steps:.3g} {time.time() - t0:.0f}s", flush=True)
    return env


archives = {}
red = args.mem > N
kw = {"mem": args.mem, "lam": args.lam}
okw = {**kw, "objective": args.objective}
for alpha in alphas:
    t0 = time.time()
    env = search.random_search(B, alpha, args.random_envs, args.random_episodes, args.device, seed=args.seed, **okw)
    record("random", alpha, env, t0)
    if args.objective == "avg":
        t0 = time.time()
        env = search.greedy_descent(B, alpha, args.greedy_envs, args.device, seed=args.seed, **kw)
        record("greedy", alpha, env, t0)
    for spec in args.sa_temps.split(","):
        ts, te = (float(x) for x in spec.split(":"))
        t0 = time.time()
        env = search.simulated_annealing(B, alpha, args.sa_chains, args.sa_steps, args.device, ts, te,
                                         seed=args.seed, **okw)
        record(f"sa_{spec}", alpha, env, t0)
        archives.setdefault("sa", env)
        if env is not archives["sa"]:
            archives["sa"].merge_archive(env)

# best SA setting per alpha, and the Pareto archive of everything SA visited
res["search"]["sa_best"] = {}
for alpha in alphas:
    key = f"{alpha:g}"
    cands = [(v[key]["cost"], m) for m, v in res["search"].items() if m.startswith("sa_") and m != "sa_best" and key in v]
    c, m = min(cands)
    res["search"]["sa_best"][key] = {**res["search"][m][key], "setting": m}
os.makedirs(args.out, exist_ok=True)
tag = (f"{args.problem}_n{N}" + (f"_m{args.mem}" if red else "") + (f"_lam{args.lam:g}" if args.lam else "")
       + ("_worst" if args.objective == "worst" else "") + f"_s{args.seed}")
with open(os.path.join(args.out, tag + ".json"), "w") as f:
    json.dump(res, f)
np.savez_compressed(os.path.join(args.out, tag + "_sa_archive.npz"), **archives["sa"].archive())
