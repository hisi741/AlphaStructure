"""Ground truth for small instances: brute-force enumeration (n <= 4) and BFS over the game graph.

--bound b : coefficients of A and Q restricted to [-b, b] (the game uses b = 1).
Writes runs/exact/<problem>_n<N>[_b<b>].json with the average-cost optimum for every
alpha and the worst-case optimum (min max(worst update, worst query), ties broken
by the average cost at alpha = 0.5).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from alphastructure import core, exact, structures  # noqa: E402
from alphastructure.problems import make_problem  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--problem", default="range_sum")
p.add_argument("--n", type=int, default=4)
p.add_argument("--bound", type=int, default=1)
p.add_argument("--max_states", type=int, default=30_000_000)
p.add_argument("--max_depth", type=int, default=None)
p.add_argument("--no_enum", action="store_true")
p.add_argument("--out", default="runs/exact")
args = p.parse_args()

B = make_problem(args.problem, args.n)
K, N = B.shape
alphas = [round(0.1 * i, 1) for i in range(1, 10)]
res = {"problem": args.problem, "n": N, "k": K, "bound": args.bound}
t0 = time.time()
bfs = exact.bfs_reachable(B, max_states=args.max_states, max_depth=args.max_depth, verbose=True, bound=args.bound)
res["bfs"] = {
    "num_states": bfs["num_states"], "complete": bfs["complete"], "depth": bfs["depth"],
    "levels": bfs["levels"], "time": time.time() - t0,
    "pareto": exact.pareto(bfs["best"].keys()),
    "optimum": {},
}
print(f"BFS: {bfs['num_states']} states, complete={bfs['complete']}, depth {bfs['depth']}, {time.time() - t0:.1f}s")
for a in alphas:
    c, key = exact.optimum(bfs["best"].keys(), N, K, a)
    depth, A = bfs["best"][key]
    res["bfs"]["optimum"][f"{a:g}"] = {"cost": c, "nnzA": key[0], "nnzQ": key[1], "depth": depth, "A": A.tolist()}
    print(f"alpha {a}: optimum {c:.4f} (nnzA {key[0]}, nnzQ {key[1]}), min moves {depth}")

# worst-case objective: max(worst update, worst query) + 0.05 * avg cost (alpha = 0.5), as in the game
wk = min(bfs["worst"], key=lambda k: (max(k), bfs["worst"][k][0]))
tie, depth, A = bfs["worst"][wk]
res["bfs"]["worst_optimum"] = {"max": max(wk), "worst_update": wk[0], "worst_query": wk[1], "avg_cost": tie,
                               "objective": max(wk) + 0.05 * tie, "depth": depth, "A": A.tolist()}
res["bfs"]["worst_pareto"] = exact.pareto(bfs["worst"].keys())
print(f"worst-case optimum: max {max(wk)} (update {wk[0]}, query {wk[1]}), avg {tie:.4f}, depth {depth}")
print(A)
print("worst-case Pareto front (update, query):", res["bfs"]["worst_pareto"])

if N <= 4 and args.bound == 1 and not args.no_enum:
    t0 = time.time()
    en = exact.enumerate_all(B)
    res["enumeration"] = {"count": en["count"], "time": time.time() - t0,
                          "pareto": exact.pareto(en["pairs"]),
                          "optimum": {f"{a:g}": exact.optimum(en["pairs"], N, K, a)[0] for a in alphas}}
    print(f"enumeration: {en['count']} valid structures, {time.time() - t0:.1f}s")
    print("reachable states / valid structures:", bfs["num_states"], "/", en["count"])

known = {}
for name, fn in structures.KNOWN.items():
    A = fn(N)
    try:
        Q = structures.solve_queries(A, B)
    except Exception:
        continue
    known[name] = {"nnzA": int(np.count_nonzero(A)), "nnzQ": int(np.count_nonzero(Q)),
                   "worst": core.worst_case(A, Q), "in_bounds": bool(np.abs(Q).max() <= 1)}
res["known"] = known
os.makedirs(args.out, exist_ok=True)
suffix = f"_b{args.bound}" if args.bound != 1 else ""
with open(os.path.join(args.out, f"{args.problem}_n{N}{suffix}.json"), "w") as f:
    json.dump(res, f, indent=1)
