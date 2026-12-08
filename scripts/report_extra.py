"""Tables for the additional experiments (written to results/extra.md).

E1  stage 2, memory size M in {N, N+1, 3N/2, 2N}
E2  stage 2, memory penalty lambda
E3  reward design / episode length (stage 2, and stage 1 at N = 16)
E4  worst-case objective (stage 1)
E5  coefficient bound (exact BFS, N = 4, 5)
E6  stage 1, N = 32 with 5x the training budget
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from alphastructure import core, structures  # noqa: E402
from alphastructure.problems import range_sum  # noqa: E402

ALPHAS = [f"{round(0.1 * i, 1):g}" for i in range(1, 10)]
out = []


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def ppo_runs(pattern):
    return [r for r in (load(d + "/result.json") for d in sorted(glob.glob(pattern))) if r]


def table(title, header, rows, note=""):
    out.append(f"\n## {title}\n")
    if note:
        out.append(note + "\n")
    out.append("| " + " | ".join(header) + " |")
    out.append("|" + "---|" * len(header))
    for r in rows:
        out.append("| " + " | ".join(r) + " |")


def fmt_row(label, vals, best=None):
    cells = []
    for i, v in enumerate(vals):
        if v is None:
            cells.append("–")
        elif best is not None and v <= best[i] + 1e-6:
            cells.append(f"**{v:.4f}**")
        else:
            cells.append(f"{v:.4f}")
    return [label] + cells


def ppo_rows(label, runs, keys=ALPHAS):
    """mean greedy / best-seed greedy / best seen in training."""
    if not runs:
        return []
    g = np.array([[r["eval"][k]["greedy_cost"] for k in keys] for r in runs])
    b = np.array([[r["archive_best"][k] for k in keys] for r in runs])
    return [(f"{label}: PPO greedy, mean of {len(runs)}", list(g.mean(0))),
            (f"{label}: PPO greedy, best seed", list(g.min(0))),
            (f"{label}: PPO best seen in training", list(b.min(0)))]


def sa_row(label, path, method="sa_best", keys=ALPHAS):
    r = load(path)
    if not r or method not in r["search"]:
        return []
    return [(label, [r["search"][method][k]["cost"] if k in r["search"][method] else None for k in keys])]


def emit(title, rows, note=""):
    rows = [r for r in rows if r]
    if not rows:
        return
    vals = np.array([[np.inf if v is None else v for v in r[1]] for r in rows])
    best = vals.min(0)
    table(title, ["method"] + [f"α={a}" for a in ALPHAS], [fmt_row(l, v, best) for l, v in rows], note)


# ------------------------------------------------------------------ E1 / E2 / E3
for n in (4, 8, 16):
    rows = []
    ex = load(f"runs/exact/range_sum_n{n}.json")
    if ex and ex["bfs"]["complete"]:
        rows.append((f"M = N: exact optimum", [ex["bfs"]["optimum"][k]["cost"] for k in ALPHAS]))
    rows += sa_row("M = N: simulated annealing", f"runs/baselines/range_sum_n{n}_s0.json")
    for m in (n + 1, n + n // 2, 2 * n):
        rows += sa_row(f"M = {m}: simulated annealing", f"runs/baselines/range_sum_n{n}_m{m}_s0.json")
        pat = f"runs/ppo_mem2n/range_sum_n{n}_s*" if m == 2 * n else f"runs/ppo_stage2/mem/range_sum_n{n}_m{m}_s*"
        rows += ppo_rows(f"M = {m}", ppo_runs(pat))
    if n == 16:
        rows += sa_row("M = 32: simulated annealing, 5x steps", "runs/baselines_long/range_sum_n16_m32_s0.json")
    emit(f"E1: memory size, range sum, N = {n}", rows,
         "Average cost (no memory penalty). Stage 2 game with the greedy query planner for M > N.")

for n in (4, 8):
    rows = []
    for lam in (0, 0.05, 0.2):
        tag = "" if lam == 0 else f"_lam{lam:g}"
        rows += sa_row(f"λ = {lam:g}: simulated annealing", f"runs/baselines/range_sum_n{n}_m{2 * n}{tag}_s0.json")
        pat = f"runs/ppo_mem2n/range_sum_n{n}_s*" if lam == 0 else f"runs/ppo_stage2/lam{lam:g}/range_sum_n{n}_m{2 * n}_s*"
        rows += ppo_rows(f"λ = {lam:g}", ppo_runs(pat))
    emit(f"E2: memory penalty λ (cost += λ · extra non-empty cells / N), M = 2N, N = {n}", rows)

for n in (4, 8, 16):
    rows = sa_row(f"M = 2N: simulated annealing", f"runs/baselines/range_sum_n{n}_m{2 * n}_s0.json")
    rows += ppo_rows("final reward, 4N steps (main run)", ppo_runs(f"runs/ppo_mem2n/range_sum_n{n}_s*"))
    for name, label in [("best", "best-so-far reward, 4N steps"), ("len8n", "final reward, 8N steps"),
                        ("best_len8n", "best-so-far reward, 8N steps")]:
        rows += ppo_rows(label, ppo_runs(f"runs/ppo_stage2/{name}/range_sum_n{n}_m{2 * n}_s*"))
    emit(f"E3: reward design and episode length, stage 2 (M = 2N), N = {n}", rows,
         "best-so-far: reward = improvement of the lowest cost seen in the episode; the episode's result "
         "is the best structure it visited.")
rows = sa_row("M = N: simulated annealing", "runs/baselines/range_sum_n16_s0.json")
rows += ppo_rows("final reward (main run)", ppo_runs("runs/ppo/range_sum_n16_s*"))
rows += ppo_rows("best-so-far reward", ppo_runs("runs/ppo_best/range_sum_n16_s*"))
emit("E3: reward design, stage 1 (M = N), N = 16", rows)

# ------------------------------------------------------------------ E4
rows = []
for n in (4, 5, 8, 16, 32):
    B = range_sum(n)
    known = []
    for name in ("array", "prefix", "fenwick", "sqrt_blocks"):
        A = structures.KNOWN[name](n)
        Q = structures.solve_queries(A, B)
        mu, mq = core.worst_case(A, Q)
        known.append(f"{name} {max(mu, mq)} ({mu}/{mq})")
    ex = load(f"runs/exact/range_sum_n{n}.json")
    exact_s = "–"
    if ex and "worst_optimum" in ex["bfs"]:
        w = ex["bfs"]["worst_optimum"]
        exact_s = f"{w['max']} ({w['worst_update']}/{w['worst_query']})"
    sa = load(f"runs/baselines/range_sum_n{n}_worst_s0.json")
    sa_s = "–"
    if sa:
        r = sa["search"]["sa_best"]["0.5"]
        sa_s = f"{int(max(r['cu'], r['cq']))} ({int(r['cu'])}/{int(r['cq'])})"
    runs = ppo_runs(f"runs/ppo_worst/range_sum_n{n}_s*")
    ppo_s = "–"
    if runs:
        vals = []
        for r in runs:
            A = np.array(r["eval"]["0.5"]["greedy_A"])
            Q = structures.solve_queries(A, B)
            mu, mq = core.worst_case(A, Q)
            vals.append((max(mu, mq), mu, mq))
        ppo_s = ", ".join(f"{m} ({u}/{q})" for m, u, q in vals)
    rows.append([str(n), exact_s, sa_s, ppo_s] + ["; ".join(known)])
table("E4: worst-case objective max(worst update, worst query), range sum",
      ["N", "exact optimum", "simulated annealing", "PPO greedy (one per seed)", "known structures"], rows,
      "Entries: max (worst update / worst query). Ties are broken by 0.05 × average cost at α = 0.5.")

# ------------------------------------------------------------------ E5
rows = []
for n in (4, 5):
    for b in (1, 2, 3):
        r = load(f"runs/exact/range_sum_n{n}" + ("" if b == 1 else f"_b{b}") + ".json")
        if not r:
            continue
        opt = [r["bfs"]["optimum"][k]["cost"] for k in ALPHAS]
        w = r["bfs"].get("worst_optimum")
        rows.append([str(n), str(b), f"{r['bfs']['num_states']:,}", "yes" if r["bfs"]["complete"] else "no (capped)",
                     " ".join(f"{v:.4f}" for v in opt),
                     f"{w['max']} ({w['worst_update']}/{w['worst_query']})" if w else "–"])
table("E5: coefficient bound |A_ij|, |Q_ij| ≤ b (exact BFS from the plain array)",
      ["N", "b", "reachable states", "complete", "average-cost optimum, α = 0.1 … 0.9", "worst-case optimum"], rows)

# ------------------------------------------------------------------ E6
rows = sa_row("simulated annealing", "runs/baselines/range_sum_n32_s0.json")
rows += sa_row("greedy descent", "runs/baselines/range_sum_n32_s0.json", method="greedy")
rows += ppo_rows("6e7 steps (main run)", ppo_runs("runs/ppo/range_sum_n32_s*"))
rows += ppo_rows("3e8 steps", ppo_runs("runs/ppo_long/range_sum_n32_s*"))
emit("E6: training budget, stage 1, N = 32", rows)

os.makedirs("results", exist_ok=True)
with open("results/extra.md", "w") as f:
    f.write("# Additional experiments\n" + "\n".join(out) + "\n")
print("\n".join(out))
