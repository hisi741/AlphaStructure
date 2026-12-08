"""Tables and figures from finished runs.

Reads   runs/exact/<problem>_n<N>.json            (scripts/exact.py)
        runs/baselines/<problem>_n<N>_s0.json     (scripts/baselines.py)
        runs/ppo/<problem>_n<N>_s<seed>/          (scripts/train.py)
Writes  results/<problem>_n<N>.md  and  figures/<problem>_n<N>_*.png

Example:  python scripts/report.py --n 4 8 16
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
from alphastructure.problems import make_problem  # noqa: E402

# categorical slots (fixed order): PPO, simulated annealing, exact
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})
KNOWN_LABEL = {"array": "plain array", "prefix": "prefix sums", "fenwick": "Fenwick tree",
               "sqrt_blocks": "block prefix sums"}

p = argparse.ArgumentParser()
p.add_argument("--problem", default="range_sum")
p.add_argument("--n", type=int, nargs="+", default=[4, 8, 16])
p.add_argument("--runs", default="runs")
p.add_argument("--ppo_dir", default="ppo")
args = p.parse_args()
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def front(nnzA, nnzQ):
    """Pareto front (sorted by nnzA) of a set of (nnzA, nnzQ) points."""
    pts, best = [], None
    for a, q in sorted(zip(nnzA, nnzQ)):
        if best is None or q < best:
            pts.append((a, q))
            best = q
    return np.array(pts)


for n in args.n:
    B = make_problem(args.problem, n)
    K, N = B.shape
    tag = f"{args.problem}_n{N}"
    out_tag = tag if args.ppo_dir == "ppo" else f"{tag}_{args.ppo_dir}"
    alphas = [round(0.1 * i, 1) for i in range(1, 10)]
    keys = [f"{a:g}" for a in alphas]
    exact = load(f"{args.runs}/exact/{tag}.json")
    base = load(f"{args.runs}/baselines/{tag}_s0.json")
    ppo_dirs = sorted(d for d in glob.glob(f"{args.runs}/{args.ppo_dir}/{tag}_s*") if os.path.exists(d + "/result.json"))
    ppo = [load(d + "/result.json") for d in ppo_dirs]
    if not ppo and not base:
        print("nothing to report for", tag)
        continue

    # ------------------------------------------------------------------ table
    known = {}
    for name, fn in structures.KNOWN.items():
        A = fn(N)
        Q = structures.solve_queries(A, B)
        known[name] = core.cost_terms(A, Q)
    rows = {}
    for name, (cu, cq) in known.items():
        rows[KNOWN_LABEL[name]] = [a * cu + (1 - a) * cq for a in alphas]
    if base:
        for m, label in [("random", "random search"), ("greedy", "greedy descent"), ("sa_best", "simulated annealing")]:
            rows[label] = [base["search"][m][k]["cost"] for k in keys]
    if ppo:
        g = np.array([[r["eval"][k]["greedy_cost"] for k in keys] for r in ppo])
        s = np.array([[r["eval"][k]["sample_best"] for k in keys] for r in ppo])
        b = np.array([[r["archive_best"][k] for k in keys] for r in ppo])
        rows[f"PPO greedy episode (mean of {len(ppo)} seeds)"] = g.mean(0)
        rows["PPO greedy episode (best seed)"] = g.min(0)
        rows["PPO best sampled episode (best seed)"] = s.min(0)
        rows["PPO best seen in training (best seed)"] = b.min(0)
    if exact:
        rows["exact optimum" if exact["bfs"]["complete"] else "BFS (incomplete)"] = \
            [exact["bfs"]["optimum"][k]["cost"] for k in keys]
    best = np.min(np.array(list(rows.values())), axis=0)
    with open(f"results/{out_tag}.md", "w") as f:
        f.write(f"# {args.problem}, N = {N} (K = {K} queries)\n\n")
        f.write("Cost = alpha * (avg cells written per update) + (1 - alpha) * (avg cells read per query). "
                "Bold = best in column.\n\n")
        f.write("| method | " + " | ".join(f"α={a}" for a in alphas) + " |\n")
        f.write("|---|" + "---|" * len(alphas) + "\n")
        for label, vals in rows.items():
            cells = [f"**{v:.4f}**" if v <= bst + 1e-6 else f"{v:.4f}" for v, bst in zip(vals, best)]
            f.write(f"| {label} | " + " | ".join(cells) + " |\n")
        if ppo:
            f.write(f"\nPPO: {len(ppo)} seeds, {ppo[0]['train_steps']:.3g} steps each, "
                    f"{np.mean([r['train_time'] for r in ppo]) / 60:.1f} min per seed.\n")
        if base:
            sa = base["search"]["sa_best"][keys[0]]
            f.write(f"Simulated annealing: {sa['steps']:.3g} steps per alpha and temperature setting.\n")
    print(open(f"results/{out_tag}.md").read())

    # ------------------------------------------------- figure: cost vs alpha
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.array(alphas)
    for name, (cu, cq) in known.items():
        y = x * cu + (1 - x) * cq
        ax.plot(x, y, color="#9a9a9a", lw=1.2, ls="--", zorder=1)
        ax.annotate(KNOWN_LABEL[name], (x[0], y[0]), xytext=(-4, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=8, color=INK2)
    if base:
        ax.plot(x, rows["simulated annealing"], color=ORANGE, lw=2, marker="s", ms=6, label="simulated annealing", zorder=3)
    if ppo:
        ax.plot(x, rows["PPO greedy episode (best seed)"], color=BLUE, lw=2, marker="o", ms=6,
                label="PPO (one greedy episode)", zorder=4)
    if exact and exact["bfs"]["complete"]:
        ax.plot(x, rows["exact optimum"], color=AQUA, lw=0, marker="x", ms=8, mew=2, label="exact optimum", zorder=5)
    lo = best.min()
    hi = max(max(v) for k, v in rows.items() if k in ("Fenwick tree", "plain array"))
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    ax.set_xlim(x[0] - 0.22, x[-1] + 0.03)
    ax.set_xticks(x)
    ax.set_xlabel("α = probability that an operation is an update")
    ax.set_ylabel("average memory cells touched per operation")
    ax.set_title(f"Cost of data structures, {args.problem}, N = {N}", loc="left", fontsize=11)
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(f"figures/{out_tag}_cost_vs_alpha.png")
    plt.close(fig)

    # --------------------------------------------- figure: update/query plane
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    sa_arc = f"{args.runs}/baselines/{tag}_s0_sa_archive.npz"
    if os.path.exists(sa_arc):
        z = np.load(sa_arc)
        fr = front(z["nnzA"], z["nnzQ"])
        ax.step(fr[:, 0] / N, fr[:, 1] / K, where="post", color=ORANGE, lw=2, label="simulated annealing (all visited)")
    if ppo_dirs:
        nA = np.concatenate([np.load(d + "/archive.npz")["nnzA"] for d in ppo_dirs])
        nQ = np.concatenate([np.load(d + "/archive.npz")["nnzQ"] for d in ppo_dirs])
        fr = front(nA, nQ)
        ax.step(fr[:, 0] / N, fr[:, 1] / K, where="post", color=BLUE, lw=2, label="PPO (all visited in training)")
    if exact and exact["bfs"]["complete"]:
        fr = np.array(exact["bfs"]["pareto"])
        ax.plot(fr[:, 0] / N, fr[:, 1] / K, color=AQUA, lw=0, marker="x", ms=8, mew=2, label="exact Pareto front")
    xmax = 0
    for name, (cu, cq) in known.items():
        ax.plot([cu], [cq], marker="D", ms=7, color="#555555", mec="white", mew=1.5, lw=0, zorder=5)
        ax.annotate(KNOWN_LABEL[name], (cu, cq), xytext=(7, 5), textcoords="offset points", fontsize=8, color=INK2)
        xmax = max(xmax, cu)
    ax.set_xlim(0.8, xmax * 1.25)
    ax.set_xlabel("average cells written per update")
    ax.set_ylabel("average cells read per query")
    ax.set_title(f"Update / query trade-off, N = {N} (lower left is better)", loc="left", fontsize=11)
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(f"figures/{out_tag}_tradeoff.png")
    plt.close(fig)

    # ------------------------------------------------ figure: learning curves
    if ppo_dirs:
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        for i, d in enumerate(ppo_dirs):
            log = [json.loads(line) for line in open(d + "/log.jsonl")]
            steps = np.array([r["steps"] for r in log])
            gap = np.array([np.mean([100 * (r["mean_final_cost"][k] / bst - 1) for k, bst in zip(keys, best)]) for r in log])
            ax.plot(steps, gap, color=BLUE, lw=1.6, alpha=0.9, label="PPO, one line per seed" if i == 0 else None)
        ax.set_yscale("log")
        ax.set_xlabel("environment steps")
        ax.set_ylabel("gap to best known cost (%)")
        ax.set_title(f"Training: mean final cost of sampled episodes, N = {N}\n(averaged over α = 0.1 … 0.9)",
                     loc="left", fontsize=11)
        ax.legend(loc="upper right", fontsize=8)
        fig.savefig(f"figures/{out_tag}_learning.png")
        plt.close(fig)

    # --------------------------------------------- figure: found structures
    src = None
    if ppo:
        bi = {k: int(np.argmin([r["eval"][k]["greedy_cost"] for r in ppo])) for k in keys}
        src = {k: np.array(ppo[bi[k]]["eval"][k]["greedy_A"]) for k in keys}
        who = "PPO greedy episode"
    elif base:
        src = {k: np.array(base["search"]["sa_best"][k]["A"]) for k in keys}
        who = "simulated annealing"
    if src:
        show = ["0.1", "0.3", "0.5", "0.7"]
        cmap = ListedColormap(["#ec4647", "#f4f4f4", "#257de0"])
        fig, axes = plt.subplots(1, len(show) + 1, figsize=(2.6 * (len(show) + 1), 3.0))
        mats = [(f"Fenwick tree", structures.fenwick(N))] + [(f"{who}\nα = {k}", src[k]) for k in show]
        for ax, (title, A) in zip(axes, mats):
            A = structures.canonical(A)
            ax.imshow(A, cmap=cmap, vmin=-1, vmax=1)
            ax.set_xticks(np.arange(N + 1) - 0.5, minor=True)
            ax.set_yticks(np.arange(N + 1) - 0.5, minor=True)
            ax.grid(which="minor", color="white", lw=1)
            ax.grid(which="major", visible=False)
            ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            Q = structures.solve_queries(A, B)
            cu, cq = core.cost_terms(A, Q)
            ax.set_title(f"{title}\nupdate {cu:.2f}, query {cq:.2f}", fontsize=8)
        fig.suptitle(f"Memory layout A (rows = cells, columns = array elements; blue = +1, red = −1), N = {N}",
                     fontsize=9, x=0.02, ha="left")
        fig.savefig(f"figures/{out_tag}_structures.png")
        plt.close(fig)
