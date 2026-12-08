"""Stage 2 (redundant memory, M = 2N): compare with stage 1 and with textbook structures.

Reads   runs/ppo_mem2n/range_sum_n<N>_s*/result.json, runs/baselines/range_sum_n<N>_m<2N>_s0.json,
        and the stage 1 results (runs/ppo, runs/baselines, runs/exact) for the same N.
Writes  results/stage2_range_sum_n<N>.md, figures/stage2_range_sum_n<N>_cost.png,
        figures/stage2_range_sum_n<N>_structures.png
"""
import argparse
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from alphastructure import core, structures  # noqa: E402
from alphastructure.problems import range_sum  # noqa: E402

BLUE, ORANGE, AQUA, INK2 = "#257de0", "#f47230", "#00b894", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e4e4", "axes.axisbelow": True, "legend.frameon": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, nargs="+", default=[4, 8, 16])
args = p.parse_args()
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)
alphas = [round(0.1 * i, 1) for i in range(1, 10)]
keys = [f"{a:g}" for a in alphas]


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


for n in args.n:
    B = range_sum(n)
    K = B.shape[0]
    rows = {}
    # textbook structures
    for name, fn in [("Fenwick tree (M = N)", lambda n: (structures.fenwick(n), None))] + \
            [(f"{k.replace('_', ' ')} (M = {fn(n)[0].shape[0]})", fn) for k, fn in structures.KNOWN_REDUNDANT.items()]:
        A, Q = fn(n)
        if Q is None:
            Q = structures.solve_queries(A, B)
        cu, cq = core.cost_terms(A, Q)
        rows[name] = [a * cu + (1 - a) * cq for a in alphas]
    # stage 1 (M = N)
    ex = load(f"runs/exact/range_sum_n{n}.json")
    if ex and ex["bfs"]["complete"]:
        rows["stage 1 exact optimum (M = N)"] = [ex["bfs"]["optimum"][k]["cost"] for k in keys]
    s1 = [load(d + "/result.json") for d in sorted(glob.glob(f"runs/ppo/range_sum_n{n}_s*"))]
    s1 = [r for r in s1 if r]
    if s1:
        rows["stage 1 PPO greedy, best seed (M = N)"] = np.min([[r["eval"][k]["greedy_cost"] for k in keys] for r in s1], 0)
    b1 = load(f"runs/baselines/range_sum_n{n}_s0.json")
    if b1:
        rows["stage 1 simulated annealing (M = N)"] = [b1["search"]["sa_best"][k]["cost"] for k in keys]
    # stage 2 (M = 2N)
    b2 = load(f"runs/baselines/range_sum_n{n}_m{2 * n}_s0.json")
    if b2:
        rows["stage 2 greedy descent (M = 2N)"] = [b2["search"]["greedy"][k]["cost"] for k in keys]
        rows["stage 2 simulated annealing (M = 2N)"] = [b2["search"]["sa_best"][k]["cost"] for k in keys]
    dirs = sorted(d for d in glob.glob(f"runs/ppo_mem2n/range_sum_n{n}_s*") if os.path.exists(d + "/result.json"))
    s2 = [load(d + "/result.json") for d in dirs]
    if s2:
        g = np.array([[r["eval"][k]["greedy_cost"] for k in keys] for r in s2])
        rows[f"stage 2 PPO greedy, mean of {len(s2)} seeds (M = 2N)"] = g.mean(0)
        rows["stage 2 PPO greedy, best seed (M = 2N)"] = g.min(0)
        rows["stage 2 PPO best seen in training (M = 2N)"] = np.min([[r["archive_best"][k] for k in keys] for r in s2], 0)
    if len(rows) <= 3:
        print("no stage 2 results for n =", n)
        continue
    best = np.min(np.array([v for v in rows.values()]), 0)
    out = f"results/stage2_range_sum_n{n}.md"
    with open(out, "w") as f:
        f.write(f"# Stage 2 (redundant memory), range sum, N = {n}\n\n")
        f.write("Cost = alpha * avg cells written per update + (1 - alpha) * avg cells read per query "
                "(no memory penalty). Bold = best in column.\n\n")
        f.write("| method | " + " | ".join(f"α={a}" for a in alphas) + " |\n|---|" + "---|" * len(alphas) + "\n")
        for label, vals in rows.items():
            f.write(f"| {label} | " + " | ".join(f"**{v:.4f}**" if v <= b + 1e-6 else f"{v:.4f}"
                                                 for v, b in zip(vals, best)) + " |\n")
    print(open(out).read())

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.array(alphas)
    for label, vals in rows.items():
        if label.startswith(("Fenwick", "segment", "sqrt")):
            ax.plot(x, vals, color="#9a9a9a", lw=1.2, ls="--")
            ax.annotate(label, (x[-1], vals[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7,
                        color=INK2, va="center")
    for label, color, mk in [("stage 1 simulated annealing (M = N)", ORANGE, "s"),
                             ("stage 2 simulated annealing (M = 2N)", AQUA, "^"),
                             ("stage 2 PPO greedy, best seed (M = 2N)", BLUE, "o")]:
        if label in rows:
            ax.plot(x, rows[label], color=color, lw=2, marker=mk, ms=6, label=label)
    ax.set_xticks(x)
    ax.set_xlabel("α = probability that an operation is an update")
    ax.set_ylabel("average memory cells touched per operation")
    ax.set_title(f"Extra memory cells (M = 2N) vs. M = N, range sum, N = {n}", loc="left", fontsize=11)
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(f"figures/stage2_range_sum_n{n}_cost.png")
    plt.close(fig)

    if s2:
        show = ["0.1", "0.3", "0.5", "0.7"]
        cmap = ListedColormap(["#ec4647", "#f4f4f4", "#257de0"])
        fig, axes = plt.subplots(1, len(show), figsize=(2.8 * len(show), 3.6))
        for ax, k in zip(axes, show):
            bi = int(np.argmin([r["eval"][k]["greedy_cost"] for r in s2]))
            A = np.array(s2[bi]["eval"][k]["greedy_A"])
            A = A[np.abs(A).sum(1) > 0]                      # drop empty cells
            A = structures.canonical(A)
            ax.imshow(A, cmap=cmap, vmin=-1, vmax=1)
            ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
            ax.set_yticks(np.arange(len(A) + 1) - 0.5, minor=True)
            ax.grid(which="minor", color="white", lw=1)
            ax.grid(which="major", visible=False)
            ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"α = {k}: {len(A)} cells\ncost {s2[bi]['eval'][k]['greedy_cost']:.3f}", fontsize=8)
        fig.suptitle(f"Stage 2 PPO structures (non-empty cells only; blue = +1, red = −1), N = {n}",
                     fontsize=9, x=0.02, ha="left")
        fig.savefig(f"figures/stage2_range_sum_n{n}_structures.png")
        plt.close(fig)
