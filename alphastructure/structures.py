"""Hand-designed data structures expressed as matrices A (square case, M = N)."""
import numpy as np


def plain_array(n):
    return np.eye(n, dtype=np.int64)


def prefix_array(n):
    return np.tril(np.ones((n, n), dtype=np.int64))


def fenwick(n):
    """Binary indexed tree: cell i (1-indexed) stores x[i - lowbit(i) + 1 .. i]."""
    A = np.zeros((n, n), dtype=np.int64)
    for i in range(1, n + 1):
        low = i & (-i)
        A[i - 1, i - low:i] = 1
    return A


def sqrt_blocks(n, block=None):
    """A square (M = N) variant of sqrt decomposition: inside every block of size
    `block` the cells hold running sums restricted to that block, and the last
    cell of each block additionally absorbs nothing else (block-local prefix sums)."""
    block = block or max(1, int(round(n ** 0.5)))
    A = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        start = (i // block) * block
        A[i, start:i + 1] = 1
    return A


def solve_queries(A, B):
    """Q with Q A = B for a square unimodular A (exact integer result)."""
    A = np.asarray(A)
    inv = np.linalg.inv(A.astype(np.float64))
    inv_r = np.rint(inv)
    if not np.allclose(inv, inv_r, atol=1e-6):
        raise ValueError("A is not unimodular")
    Q = np.asarray(B, dtype=np.int64) @ inv_r.astype(np.int64)
    assert np.array_equal(Q @ A, B)
    return Q


KNOWN = {
    "array": plain_array,
    "prefix": prefix_array,
    "fenwick": fenwick,
    "sqrt_blocks": sqrt_blocks,
}


def canonical(A):
    """Normal form for display: flip the sign of rows whose first non-zero entry is
    negative and sort the rows by (first non-zero column, last non-zero column).
    Row order and row signs do not change any cost."""
    A = np.asarray(A).copy()
    keys = []
    for r in range(A.shape[0]):
        nz = np.flatnonzero(A[r])
        if len(nz) == 0:
            keys.append((A.shape[1], A.shape[1]))
            continue
        if A[r, nz[0]] < 0:
            A[r] = -A[r]
        keys.append((int(nz[0]), int(nz[-1])))
    order = sorted(range(A.shape[0]), key=lambda r: keys[r])
    return A[order]


def describe(A):
    """One line per memory cell, e.g. 'x[3..6]' for an interval sum (1-indexed)."""
    out = []
    for row in canonical(A):
        nz = np.flatnonzero(row)
        if len(nz) == 0:
            out.append("0")
        elif np.all(row[nz[0]:nz[-1] + 1] == 1):
            out.append(f"x[{nz[0] + 1}]" if len(nz) == 1 else f"x[{nz[0] + 1}..{nz[-1] + 1}]")
        else:
            out.append(" ".join(("+" if row[c] > 0 else "-") + f"x[{c + 1}]" for c in nz))
    return out


def is_interval_structure(A):
    """True if every cell stores the sum of one contiguous interval."""
    for row in canonical(A):
        nz = np.flatnonzero(row)
        if len(nz) == 0 or not np.all(row[nz[0]:nz[-1] + 1] == 1):
            return False
    return True


# ---------------------------------------------------------------------------
# Textbook structures with redundant memory (M > N), with their textbook query
# algorithms.  Each returns (A, Q) with Q A = B for the range-sum problem.
# ---------------------------------------------------------------------------
def segment_tree(n):
    """Segment tree on [0, n): one cell per node, queries by canonical decomposition."""
    nodes = []                       # (lo, hi) half-open

    def build(lo, hi):
        idx = len(nodes)
        nodes.append((lo, hi))
        if hi - lo > 1:
            mid = (lo + hi) // 2
            left = build(lo, mid)
            right = build(mid, hi)
            children[idx] = (left, right)
        return idx

    children = {}
    build(0, n)
    A = np.zeros((len(nodes), n), dtype=np.int64)
    for i, (lo, hi) in enumerate(nodes):
        A[i, lo:hi] = 1

    def cover(idx, l, r, out):
        lo, hi = nodes[idx]
        if r <= lo or hi <= l:
            return
        if l <= lo and hi <= r:
            out.append(idx)
            return
        for c in children[idx]:
            cover(c, l, r, out)

    rows = []
    for l in range(n):
        for r in range(l, n):
            used = []
            cover(0, l, r + 1, used)
            q = np.zeros(len(nodes), dtype=np.int64)
            q[used] = 1
            rows.append(q)
    return A, np.array(rows)


def sqrt_decomposition(n, block=None):
    """Plain array plus one cell per block; a query reads the full blocks inside
    the range and the loose elements at both ends."""
    block = block or max(1, int(round(n ** 0.5)))
    nb = (n + block - 1) // block
    A = np.zeros((n + nb, n), dtype=np.int64)
    A[:n] = np.eye(n, dtype=np.int64)
    for b in range(nb):
        A[n + b, b * block:min(n, (b + 1) * block)] = 1
    rows = []
    for l in range(n):
        for r in range(l, n):
            q = np.zeros(n + nb, dtype=np.int64)
            i = l
            while i <= r:
                if i % block == 0 and min(n, i + block) - 1 <= r:
                    q[n + i // block] = 1
                    i += block
                else:
                    q[i] = 1
                    i += 1
            rows.append(q)
    return A, np.array(rows)


KNOWN_REDUNDANT = {"segment_tree": segment_tree, "sqrt_decomposition": sqrt_decomposition}
