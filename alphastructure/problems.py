"""Problem definitions.

A problem is fully described by its query matrix B (K x N, entries in {0, 1}):
row j is the indicator vector of the j-th query, so the answers to all queries
on the array x are B @ x.  Changing the problem means changing B, nothing else.
"""
import numpy as np


def range_sum(n):
    """Point Add Range Sum: all contiguous intervals [l, r].  K = n(n+1)/2."""
    rows = []
    for l in range(n):
        for r in range(l, n):
            row = np.zeros(n, dtype=np.int8)
            row[l:r + 1] = 1
            rows.append(row)
    return np.array(rows)


def prefix_sum(n):
    """Point Add Prefix Sum: intervals [1, r].  K = n."""
    return np.tril(np.ones((n, n), dtype=np.int8))


def suffix_sum(n):
    """Point Add Suffix Sum: intervals [l, n].  K = n."""
    return np.triu(np.ones((n, n), dtype=np.int8))


def cyclic_range_sum(n):
    """Range sum on a ring: every cyclic interval.  K = n(n-1) + 1."""
    rows = []
    for start in range(n):
        for length in range(1, n):
            row = np.zeros(n, dtype=np.int8)
            for d in range(length):
                row[(start + d) % n] = 1
            rows.append(row)
    rows.append(np.ones(n, dtype=np.int8))
    return np.array(rows)


def rect_sum_2d(h, w):
    """2D rectangle sum on an h x w grid (cells flattened row-major)."""
    rows = []
    for r0 in range(h):
        for r1 in range(r0, h):
            for c0 in range(w):
                for c1 in range(c0, w):
                    g = np.zeros((h, w), dtype=np.int8)
                    g[r0:r1 + 1, c0:c1 + 1] = 1
                    rows.append(g.reshape(-1))
    return np.array(rows)


def make_problem(name, n):
    """Return the query matrix B of problem `name` on an array of n elements."""
    if name == "range_sum":
        return range_sum(n)
    if name == "prefix_sum":
        return prefix_sum(n)
    if name == "suffix_sum":
        return suffix_sum(n)
    if name == "cyclic_range_sum":
        return cyclic_range_sum(n)
    if name == "rect_sum_2d":
        h = int(round(n ** 0.5))
        if h * h != n:
            raise ValueError("rect_sum_2d needs a square number of cells")
        return rect_sum_2d(h, h)
    raise ValueError(f"unknown problem {name!r}")


PROBLEMS = ["range_sum", "prefix_sum", "suffix_sum", "cyclic_range_sum", "rect_sum_2d"]
