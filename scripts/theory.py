"""Checks for the mathematical analysis of the range-sum results.

Interval cells = edges of a graph on the prefix points 0..N:
a cell storing x_l + ... + x_r (0-indexed) is the edge (l, r+1).
For such structures
    ||A||_0      = sum of edge lengths                       (update cost)
    update at p  = number of edges crossing the gap (p, p+1)
    query (u,v)  = shortest-path distance in the graph        (query cost)
so for M = N (spanning tree) ||Q||_0 is the Wiener index of the tree.

Writes results/theory.json and prints a summary.
"""
import glob
import itertools
import json
import sys
import time
from functools import lru_cache

import numpy as np

sys.path.insert(0, ".")
from alphastructure.structures import canonical, fenwick  # noqa: E402

sys.setrecursionlimit(100000)
ALPHAS = [round(0.1 * i, 1) for i in range(1, 10)]
OUT = {}


# ---------------------------------------------------------------- graph tools
def apsp(n, edges):
    D = np.full((n, n), 10 ** 6, dtype=np.int64)
    np.fill_diagonal(D, 0)
    for u, v in edges:
        D[u, v] = D[v, u] = 1
    for k in range(n):
        D = np.minimum(D, D[:, k:k + 1] + D[k:k + 1, :])
    return D


def stats(N, edges):
    n = N + 1
    D = apsp(n, edges)
    iu = np.triu_indices(n, 1)
    d = D[iu]
    cut = np.zeros(N, dtype=np.int64)
    for u, v in edges:
        a, b = min(u, v), max(u, v)
        cut[a:b] += 1
    return dict(U=int(sum(abs(u - v) for u, v in edges)), W=int(d.sum()),
                diam=int(d.max()), maxU=int(cut.max()), connected=bool(d.max() < 10 ** 6))


def cost(N, a, U, W):
    K = N * (N + 1) // 2
    return a * U / N + (1 - a) * W / K


def edges_of(A):
    """Interval structure -> list of edges, else None."""
    out = []
    for row in canonical(np.asarray(A)):
        nz = np.flatnonzero(row)
        if len(nz) == 0:
            continue
        if not np.all(row[nz[0]:nz[-1] + 1] == 1):
            return None
        out.append((int(nz[0]), int(nz[-1]) + 1))
    return out


def is_laminar_tree(N, edges):
    """Is there a root such that every subtree occupies a contiguous set of points?"""
    n = N + 1
    if len(edges) != N:
        return False
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    for root in range(n):
        ok = True

        def dfs(x, p):
            nonlocal ok
            lo = hi = x
            cnt = 1
            for y in adj[x]:
                if y != p:
                    a, b, c = dfs(y, x)
                    lo, hi, cnt = min(lo, a), max(hi, b), cnt + c
            if hi - lo + 1 != cnt:
                ok = False
            return lo, hi, cnt
        dfs(root, -1)
        if ok:
            return True
    return False


# ---------------------------------------------------------------- laminar DP
def laminar_dp(N, a):
    """Exact optimum over spanning trees whose subtrees are contiguous."""
    n, K = N + 1, N * (N + 1) // 2
    wU, wQ = a / N, (1 - a) / K
    ch_blk, ch_L, ch_R = {}, {}, {}

    @lru_cache(None)
    def blk(x, z, p):           # block [x,z] hung below parent p
        s = z - x + 1
        best, arg = float("inf"), None
        for r in range(x, z + 1):
            v = L(x, r) + R(r, z) + wU * abs(p - r)
            if v < best:
                best, arg = v, r
        ch_blk[(x, z, p)] = arg
        return best + wQ * s * (n - s)

    @lru_cache(None)
    def L(x, p):                # cover [x, p-1] with blocks hung below p
        if x == p:
            return 0.0
        best, arg = float("inf"), None
        for z in range(x, p):
            v = blk(x, z, p) + L(z + 1, p)
            if v < best:
                best, arg = v, z
        ch_L[(x, p)] = arg
        return best

    @lru_cache(None)
    def R(p, y):                # cover [p+1, y] with blocks hung below p
        if y == p:
            return 0.0
        best, arg = float("inf"), None
        for z in range(p + 1, y + 1):
            v = R(p, z - 1) + blk(z, y, p)
            if v < best:
                best, arg = v, z
        ch_R[(p, y)] = arg
        return best

    # build bottom-up by interval length to keep recursion shallow
    for length in range(0, n + 1):
        for x in range(0, n - length + 1):
            p = x + length
            if p <= N:
                L(x, p)
            R(x, min(N, x + length))
    vals = [L(0, c) + R(c, N) for c in range(n)]
    root = int(np.argmin(vals))
    edges = []

    def build_L(x, p):
        if x == p:
            return
        z = ch_L[(x, p)]
        build_blk(x, z, p)
        build_L(z + 1, p)

    def build_R(p, y):
        if y == p:
            return
        z = ch_R[(p, y)]
        build_R(p, z - 1)
        build_blk(z, y, p)

    def build_blk(x, z, p):
        r = ch_blk[(x, z, p)]
        edges.append((min(p, r), max(p, r)))
        build_L(x, r)
        build_R(r, z)

    build_L(0, root)
    build_R(root, N)
    return float(vals[root]), root, sorted(edges)


# ---------------------------------------------------------------- tree enumeration
def prufer_trees(n):
    for seq in itertools.product(range(n), repeat=n - 2):
        deg = [1] * n
        for x in seq:
            deg[x] += 1
        edges = []
        for x in seq:
            leaf = deg.index(1)
            edges.append((min(leaf, x), max(leaf, x)))
            deg[leaf] -= 1
            deg[x] -= 1
        u, v = [i for i in range(n) if deg[i] == 1]
        edges.append((u, v))
        yield edges


def pareto(points):
    pts = sorted(set(points))
    front, best = [], None
    for u, w in pts:
        if best is None or w < best:
            front.append((u, w))
            best = w
    return front


# ---------------------------------------------------------------- searched results
def searched(N):
    """Best SA / greedy / PPO costs per alpha from the experiment files."""
    res = {}
    for f in glob.glob(f"runs/baselines/range_sum_n{N}_s*.json"):
        d = json.load(open(f))
        for meth in ("greedy", "sa_best"):
            for a, v in d["search"].get(meth, {}).items():
                key = "sa" if meth == "sa_best" else "greedy"
                r = res.setdefault(a, {})
                if v["cost"] < r.get(key, (9e9,))[0]:
                    r[key] = (v["cost"], v["A"])
    for f in glob.glob(f"runs/ppo/range_sum_n{N}_s*/result.json"):
        d = json.load(open(f))
        for a, v in d["eval"].items():
            r = res.setdefault(a, {})
            r.setdefault("ppo_all", []).append(v["greedy_cost"])
    return res


def main():
    t0 = time.time()
    # ---- 1. exhaustive trees vs exact optimum over all matrices (N = 4, 5)
    enum = {}
    for N in range(2, 8):
        pts, worst, lam_pts = [], 99, []
        worst_ex = None
        for e in prufer_trees(N + 1):
            s = stats(N, e)
            pts.append((s["U"], s["W"]))
            w = max(s["maxU"], s["diam"])
            if w < worst:
                worst, worst_ex = w, e
        fr = pareto(pts)
        enum[N] = dict(num_trees=len(pts), pareto=fr, worst=worst, worst_example=worst_ex)
        print(f"N={N}: {len(pts)} trees, tree Pareto {fr}, min max(update,query) {worst} e.g. {worst_ex}", flush=True)
    for N in (4, 5):
        ex = json.load(open(f"runs/exact/range_sum_n{N}.json"))
        print(f"N={N}: exact Pareto over all reachable matrices {ex['bfs']['pareto']}; worst {ex['bfs']['worst_optimum']}")
        enum[N]["exact_pareto"] = ex["bfs"]["pareto"]
    OUT["enumeration"] = {str(k): v for k, v in enum.items()}

    # ---- 2. laminar DP vs exhaustive trees (N <= 7) and vs search (N = 8, 16, 32)
    dp = {}
    for N in (4, 5, 6, 7, 8, 16, 32, 64):
        rows = {}
        for a in ALPHAS:
            c, root, e = laminar_dp(N, a)
            s = stats(N, e)
            assert abs(cost(N, a, s["U"], s["W"]) - c) < 1e-9, (N, a)
            rows[str(a)] = dict(cost=c, root=root, edges=e, **s)
            if N <= 7:
                tree_best = min(cost(N, a, u, w) for u, w in enum[N]["pareto"])
                rows[str(a)]["all_trees_best"] = tree_best
        dp[N] = rows
        print(f"DP N={N} done ({time.time() - t0:.0f}s)", flush=True)
    OUT["dp"] = {str(k): v for k, v in dp.items()}

    comp = {}
    for N in (4, 5, 8, 16, 32):
        sr = searched(N)
        comp[N] = {}
        for a in ALPHAS:
            k = str(a)
            r = sr.get(k, {})
            row = dict(dp=dp[N][k]["cost"])
            for key in ("sa", "greedy"):
                if key in r:
                    row[key] = r[key][0]
                    e = edges_of(r[key][1])
                    row[key + "_interval"] = e is not None
                    row[key + "_laminar"] = bool(e is not None and is_laminar_tree(N, e))
            if "ppo_all" in r:
                row["ppo_best"] = min(r["ppo_all"])
                row["ppo_mean"] = float(np.mean(r["ppo_all"]))
            comp[N][k] = row
    OUT["comparison"] = {str(k): v for k, v in comp.items()}
    for N, rows in comp.items():
        print(f"\nN={N}  alpha | DP-opt | SA | greedy | PPO best | PPO mean | SA interval/laminar")
        for k, r in rows.items():
            print(f"  {k} | {r['dp']:.4f} | {r.get('sa', float('nan')):.4f} | {r.get('greedy', float('nan')):.4f} | "
                  f"{r.get('ppo_best', float('nan')):.4f} | {r.get('ppo_mean', float('nan')):.4f} | "
                  f"{r.get('sa_interval')}/{r.get('sa_laminar')}")

    # Fenwick as a laminar tree
    fw = {}
    for N in (8, 16, 32, 64):
        e = edges_of(fenwick(N))
        s = stats(N, e)
        fw[N] = dict(**s, laminar=is_laminar_tree(N, e))
    OUT["fenwick"] = {str(k): v for k, v in fw.items()}
    print("\nFenwick as tree:", fw)

    # ---- 3. worst-case structures found by search
    wc = {}
    for N in (8, 16, 32):
        for f in glob.glob(f"runs/baselines/range_sum_n{N}_worst_s*.json"):
            d = json.load(open(f))
            for a, v in d["search"]["sa_best"].items():
                e = edges_of(v["A"])
                wc.setdefault(str(N), []).append(dict(alpha=a, cu=v["cu"], cq=v["cq"],
                                                      interval=e is not None,
                                                      edges=e, stats=stats(N, e) if e else None))
    OUT["worst_search"] = wc
    for N, rows in wc.items():
        best = min(rows, key=lambda r: max(r["cu"], r["cq"]))
        print(f"worst N={N}: best SA max(update,query)={max(best['cu'], best['cq'])} interval={best['interval']} edges={best['edges']}")

    # ---- 4. stage 2: graphs with M > N interval cells
    st2 = {}
    N = 4
    allE = [(u, v) for u in range(N + 1) for v in range(u + 1, N + 1)]
    graphs = []
    for mask in range(1, 1 << len(allE)):
        e = [allE[i] for i in range(len(allE)) if mask >> i & 1]
        if len(e) < N:
            continue
        s = stats(N, e)
        if s["connected"]:
            graphs.append((len(e), s["U"], s["W"], e))
    for M in (4, 5, 6, 8, 10):
        rows = {}
        for a in ALPHAS:
            c, g = min((cost(N, a, U, W), (m, U, W, e)) for m, U, W, e in graphs if m <= M)
            rows[str(a)] = dict(cost=c, cells=g[0], U=g[1], W=g[2], edges=g[3])
        st2[f"n4_m{M}"] = rows
    print("\nstage 2, N=4, exact optimum over interval graphs (alpha=0.1):",
          {M: st2[f'n4_m{M}']['0.1']['cost'] for M in (4, 5, 6, 8, 10)})

    rng = np.random.default_rng(0)

    def graph_sa(N, M, a, start, steps, T0=0.05, T1=0.0005):
        allE = [(u, v) for u in range(N + 1) for v in range(u + 1, N + 1)]
        cur = set(start)
        s = stats(N, cur)
        cc = cost(N, a, s["U"], s["W"])
        best = (cc, sorted(cur))
        for t in range(steps):
            T = T0 * (T1 / T0) ** (t / steps)
            new = set(cur)
            mv = rng.random()
            if mv < 0.35 and len(new) < M:
                new.add(allE[rng.integers(len(allE))])
            elif mv < 0.6 and len(new) > N:
                new.remove(list(new)[rng.integers(len(new))])
            else:
                new.remove(list(new)[rng.integers(len(new))])
                new.add(allE[rng.integers(len(allE))])
            if len(new) < N:
                continue
            s = stats(N, new)
            if not s["connected"]:
                continue
            c = cost(N, a, s["U"], s["W"])
            if c <= cc or rng.random() < np.exp((cc - c) / T):
                cur, cc = new, c
                if c < best[0] - 1e-12:
                    best = (c, sorted(cur))
        return best

    for N, Ms, steps in ((8, (8, 9, 12, 16), 40000), (16, (16, 17, 24, 32), 60000)):
        for M in Ms:
            rows = {}
            for a in (0.1, 0.3, 0.5):
                start = dp[N][str(a)]["edges"]
                best = min(graph_sa(N, M, a, start, steps) for _ in range(3))
                s = stats(N, best[1])
                rows[str(a)] = dict(cost=best[0], cells=len(best[1]), edges=best[1], **s)
            st2[f"n{N}_m{M}"] = rows
            print(f"stage 2 graph search N={N} M={M}:",
                  {a: (round(r['cost'], 4), r['cells']) for a, r in rows.items()},
                  f"({time.time() - t0:.0f}s)", flush=True)
    # env SA results for comparison
    env2 = {}
    for f in sorted(glob.glob("runs/baselines*/range_sum_n*_m*_s0.json")):
        if "lam" in f:
            continue
        d = json.load(open(f))
        env2[f] = {a: v["cost"] for a, v in d["search"]["sa_best"].items() if a in ("0.1", "0.3", "0.5")}
    OUT["stage2_graph"] = st2
    OUT["stage2_env_sa"] = env2
    for f, r in env2.items():
        print("env SA", f, {a: round(c, 4) for a, c in r.items()})

    json.dump(OUT, open("results/theory.json", "w"), indent=1, default=str)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
