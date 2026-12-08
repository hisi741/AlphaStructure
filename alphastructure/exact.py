"""Exact results for small instances (ground truth for the learning experiments).

enumerate_all : every A in {-1,0,1}^(n x n) that is a valid structure (n <= 4).
bfs_reachable : every state the game can reach from the plain array, with the
                minimum number of moves needed to reach it.
"""
import numpy as np

from . import core


def _decode(codes, n):
    digits = np.empty((len(codes), n * n), dtype=np.int8)
    c = codes.copy()
    for p in range(n * n):
        digits[:, p] = c % 3 - 1
        c //= 3
    return digits.reshape(-1, n, n)


def _encode(A, bound=1):
    """Integer code of matrices with entries in [-bound, bound] (must fit in int64)."""
    n2 = A.shape[1] * A.shape[2]
    base = 2 * bound + 1
    assert n2 * np.log2(base) < 62, "matrix too large for the int64 state code"
    w = base ** np.arange(n2, dtype=np.int64)
    return (A.reshape(len(A), n2).astype(np.int64) + bound) @ w


def enumerate_all(B, chunk=2_000_000):
    """All bounded structures for the n-element problem B (brute force, n <= 4).
    Returns dict: pairs -> array of distinct (nnzA, nnzQ), count -> number of structures."""
    B = np.asarray(B, dtype=np.int64)
    n = B.shape[1]
    assert n <= 4, "brute force is only feasible for n <= 4"
    total = 3 ** (n * n)
    best = {}
    count = 0
    for start in range(0, total, chunk):
        codes = np.arange(start, min(total, start + chunk), dtype=np.int64)
        A = _decode(codes, n).astype(np.float64)
        det = np.linalg.det(A)
        keep = np.abs(np.abs(det) - 1) < 1e-6
        A = A[keep]
        inv = np.rint(np.linalg.inv(A))
        ok = np.abs(inv).max(axis=(1, 2)) <= 1
        A, inv = A[ok], inv[ok]
        Q = np.einsum("kn,enm->ekm", B.astype(np.float64), inv)
        ok = np.abs(Q).max(axis=(1, 2)) <= 1
        A, Q = A[ok], Q[ok]
        count += len(A)
        nA = np.count_nonzero(A, axis=(1, 2))
        nQ = np.count_nonzero(Q, axis=(1, 2))
        for a, q, mat in zip(nA, nQ, A):
            key = (int(a), int(q))
            if key not in best:
                best[key] = mat.astype(np.int8)
    return {"pairs": np.array(sorted(best)), "count": count, "examples": best}


def bfs_reachable(B, max_states=50_000_000, max_depth=None, verbose=False, bound=1):
    """Breadth-first search over the game graph from the plain array, with all
    entries of A and Q restricted to [-bound, bound] (the game uses bound = 1).
    Also records, for every (worst update, worst query) pair, the reachable state
    with the smallest average cost at alpha = 0.5 (objective "worst").
    Returns dict with, for every distinct (nnzA, nnzQ) pair, the minimum depth
    and one example matrix; `complete` tells whether the whole graph was explored."""
    B = np.asarray(B, dtype=np.int64)
    k, n = B.shape
    A0, Q0 = core.initial_state(B)
    fA = A0[None].astype(np.int8)
    fQ = Q0[None].astype(np.int8)
    visited = _encode(fA, bound)
    best = {}
    worst = {}       # (max update, max query) -> (avg cost at alpha 0.5, depth, example A)
    depth = 0
    complete = True
    levels = []
    while len(fA) > 0:
        nA = np.count_nonzero(fA, axis=(1, 2))
        nQ = np.count_nonzero(fQ, axis=(1, 2))
        pairs, first = np.unique(np.stack([nA, nQ], 1), axis=0, return_index=True)
        for (a, q), idx in zip(pairs, first):
            key = (int(a), int(q))
            if key not in best:
                best[key] = (depth, fA[idx].copy())
        mU = np.count_nonzero(fA, axis=1).max(1)
        mQ = np.count_nonzero(fQ, axis=2).max(1)
        tie = 0.5 * nA / n + 0.5 * nQ / k
        order = np.lexsort((tie, mQ, mU))
        keys = np.stack([mU[order], mQ[order]], 1)
        _, first = np.unique(keys, axis=0, return_index=True)
        for f in first:
            idx = order[f]
            key = (int(mU[idx]), int(mQ[idx]))
            if key not in worst or tie[idx] < worst[key][0] - 1e-12:
                worst[key] = (float(tie[idx]), depth if key not in worst else worst[key][1], fA[idx].copy())
        levels.append(len(fA))
        if verbose:
            print(f"depth {depth}: frontier {len(fA)}, visited {len(visited)}", flush=True)
        if max_depth is not None and depth >= max_depth:
            complete = False
            break
        newA, newQ = [], []
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                for sgn in (1, -1):
                    row = fA[:, i, :].astype(np.int16) + sgn * fA[:, j, :]
                    col = fQ[:, :, j].astype(np.int16) - sgn * fQ[:, :, i]
                    ok = (np.abs(row).max(1) <= bound) & (np.abs(col).max(1) <= bound)
                    if not ok.any():
                        continue
                    a2 = fA[ok].copy()
                    q2 = fQ[ok].copy()
                    a2[:, i, :] = row[ok]
                    q2[:, :, j] = col[ok]
                    newA.append(a2)
                    newQ.append(q2)
        if not newA:
            break
        newA = np.concatenate(newA)
        newQ = np.concatenate(newQ)
        codes = _encode(newA, bound)
        codes, first = np.unique(codes, return_index=True)
        fresh = ~np.isin(codes, visited, assume_unique=True)
        codes, first = codes[fresh], first[fresh]
        fA, fQ = newA[first], newQ[first]
        visited = np.union1d(visited, codes)
        depth += 1
        if len(visited) > max_states:
            complete = False
            break
    return {"best": best, "worst": worst, "num_states": int(len(visited)), "depth": depth,
            "complete": complete, "levels": levels}


def pareto(pairs):
    """Lower-left Pareto front of an iterable of (nnzA, nnzQ)."""
    front = []
    best_q = None
    for a, q in sorted((int(a), int(q)) for a, q in pairs):
        if best_q is None or q < best_q:
            front.append((int(a), int(q)))
            best_q = q
    return front


def optimum(pairs, n, k, alpha):
    """Minimum cost over (nnzA, nnzQ) pairs for the given alpha."""
    pairs = np.asarray(list(pairs), dtype=np.float64)
    c = alpha * pairs[:, 0] / n + (1 - alpha) * pairs[:, 1] / k
    b = int(np.argmin(c))
    return float(c[b]), (int(pairs[b, 0]), int(pairs[b, 1]))
