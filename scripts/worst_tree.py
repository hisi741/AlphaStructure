"""Smallest W such that some spanning tree of the prefix points 0..N has
diameter <= W (worst query) and cutwidth <= W (worst update), by MILP.

Even W = 2h: one root, depth <= h.  Odd W = 2h+1: two roots joined by an
edge, each with depth <= h.  Usage: python scripts/worst_tree.py W N [time_limit]
"""
import json
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


def feasible(W, N, time_limit=3600):
    n = N + 1
    h, R = W // 2, 1 + W % 2
    H = h + 1                                   # depth levels 0..h
    P = [(v, u) for v in range(n) for u in range(n) if u != v]
    RR = [(a, b) for a in range(n) for b in range(a + 1, n)] if R == 2 else []
    iP = {e: i for i, e in enumerate(P)}
    iY = {(v, d): len(P) + v * H + d for v in range(n) for d in range(H)}
    iR = {e: len(P) + n * H + i for i, e in enumerate(RR)}
    nv = len(P) + n * H + len(RR)
    rows, lo, hi = [], [], []

    def add(coef, l, u):
        rows.append(coef)
        lo.append(l)
        hi.append(u)

    for v in range(n):                          # one depth per vertex
        add({iY[v, d]: 1 for d in range(H)}, 1, 1)
        c = {iP[v, u]: 1 for u in range(n) if u != v}   # parent iff not a root
        c[iY[v, 0]] = 1
        add(c, 1, 1)
    add({iY[v, 0]: 1 for v in range(n)}, R, R)
    for (v, u), i in iP.items():                # parent is one level up
        for d in range(H - 1):
            add({i: 1, iY[v, d + 1]: 1, iY[u, d]: -1}, -np.inf, 1)
    if R == 2:
        add({i: 1 for i in iR.values()}, 1, 1)
        for (a, b), i in iR.items():
            add({i: 1, iY[a, 0]: -1}, -np.inf, 0)
            add({i: 1, iY[b, 0]: -1}, -np.inf, 0)
    for g in range(N):                          # cut between g and g+1
        c = {i: 1 for (v, u), i in iP.items() if min(u, v) <= g < max(u, v)}
        c.update({i: 1 for (a, b), i in iR.items() if a <= g < b})
        add(c, -np.inf, W)
    Amat = lil_matrix((len(rows), nv))
    for r, c in enumerate(rows):
        for j, x in c.items():
            Amat[r, j] = x
    res = milp(np.zeros(nv), integrality=np.ones(nv), bounds=Bounds(0, 1),
               constraints=LinearConstraint(Amat.tocsr(), lo, hi),
               options=dict(time_limit=time_limit, disp=False))
    if res.status == 0:
        x = np.round(res.x).astype(int)
        edges = sorted((min(u, v), max(u, v)) for (v, u), i in iP.items() if x[i])
        edges += [e for e, i in iR.items() if x[i]]
        return True, sorted(edges)
    return (False if res.status == 2 else None), res.message


if __name__ == "__main__":
    W, N = int(sys.argv[1]), int(sys.argv[2])
    tl = float(sys.argv[3]) if len(sys.argv) > 3 else 3600
    t = time.time()
    ok, info = feasible(W, N, tl)
    print(json.dumps(dict(W=W, N=N, feasible=ok, info=info, time=round(time.time() - t, 1))), flush=True)
