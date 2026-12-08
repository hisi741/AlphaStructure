"""Hybrid check: start local search from the structure a trained PPO policy builds.

For every finished stage 1 run and every alpha: take the structure of the greedy
episode, then (a) greedy descent with random tie-breaking, (b) a short, cold
simulated annealing run, both starting from that structure.  Compares with
simulated annealing from the plain array (scripts/baselines.py) and its step count.

Example:  python scripts/polish.py --n 16 32
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from alphastructure import core, search, structures  # noqa: E402
from alphastructure.problems import make_problem  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--problem", default="range_sum")
p.add_argument("--n", type=int, nargs="+", default=[16, 32])
p.add_argument("--ppo_dir", default="ppo")
p.add_argument("--device", default="cuda")
p.add_argument("--chains", type=int, default=256)
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--t_start", type=float, default=0.03)
p.add_argument("--t_end", type=float, default=0.001)
args = p.parse_args()
alphas = [round(0.1 * i, 1) for i in range(1, 10)]
os.makedirs("results", exist_ok=True)
out = {}
for n in args.n:
    B = make_problem(args.problem, n).astype(np.int64)
    tag = f"{args.problem}_n{n}"
    base = json.load(open(f"runs/baselines/{tag}_s0.json"))
    runs = sorted(d for d in glob.glob(f"runs/{args.ppo_dir}/{tag}_s*") if os.path.exists(d + "/result.json"))
    rows = {"ppo": [], "greedy": [], "sa": []}
    for d in runs:
        r = json.load(open(d + "/result.json"))
        g, s, pp = [], [], []
        for a in alphas:
            A = np.array(r["eval"][f"{a:g}"]["greedy_A"], dtype=np.int64)
            Q = structures.solve_queries(A, B)
            pp.append(core.cost(A, Q, a))
            for name, fn, acc in [
                ("greedy", lambda: search.greedy_descent(B, a, args.chains, args.device, init=(A, Q)), g),
                ("sa", lambda: search.simulated_annealing(B, a, args.chains, args.steps, args.device,
                                                           args.t_start, args.t_end, init=(A, Q)), s)]:
                env = fn()
                c, _, _, A2 = env.best_for_alpha(a)
                Q2 = structures.solve_queries(A2.astype(np.int64), B)        # independent check
                assert abs(core.cost(A2, Q2, a) - c) < 1e-5 and np.abs(Q2).max() <= 1
                acc.append(c)
        rows["ppo"].append(pp), rows["greedy"].append(g), rows["sa"].append(s)
        print(d, "done", flush=True)
    ref = [base["search"]["sa_best"][f"{a:g}"]["cost"] for a in alphas]
    gr = [base["search"]["greedy"][f"{a:g}"]["cost"] for a in alphas]
    best_known = np.minimum(ref, gr)
    out[tag] = {"alphas": alphas, "sa_scratch": ref, "greedy_scratch": gr,
                "sa_scratch_steps": base["search"]["sa_best"]["0.5"]["steps"],
                "polish_sa_steps": args.chains * args.steps, **{k: v for k, v in rows.items()}}
    print(f"\n## {tag}: gap to the best known cost (min of SA / greedy from the plain array), %, mean over alpha")
    for label, arr in [("PPO greedy episode", rows["ppo"]), ("PPO + greedy descent", rows["greedy"]),
                       (f"PPO + short SA ({args.chains * args.steps:.2g} steps)", rows["sa"])]:
        arr = np.array(arr)
        gap = 100 * (arr / best_known - 1)
        print(f"{label:34s} mean over seeds {gap.mean():6.2f}   best seed per alpha {100 * (arr.min(0) / best_known - 1).mean():6.2f}"
              f"   worst alpha (best seed) {100 * (arr.min(0) / best_known - 1).max():6.2f}")
    print("per alpha, best seed, PPO + short SA:", " ".join(f"{v:.4f}" for v in np.array(rows["sa"]).min(0)))
    print("per alpha, best known from scratch:  ", " ".join(f"{v:.4f}" for v in best_known))
with open(f"results/polish_{args.problem}_{args.ppo_dir}.json", "w") as f:
    json.dump(out, f)
