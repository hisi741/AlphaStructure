"""Reference (NumPy) implementation of the AlphaStructure game.

State:  A (M x N) -- memory cells y = A x;  Q (K x M) -- query plans, Q A = B.
Action: (i, j, k), k in {+1, -1}:  y_i <- y_i + k * y_j, i.e.
            A[i, :] += k * A[j, :]      (row operation,      A' = E A)
            Q[:, j] -= k * Q[:, i]      (column operation,   Q' = Q E^-1)
        so Q' A' = Q A = B for every action.
Cost:   alpha * nnz(A) / N + (1 - alpha) * nnz(Q) / K
        (average number of cells written per update / read per query).

Action index layout (m = number of memory cells):
    a = s * m * m + i * m + j,   s = 0 for k = +1, s = 1 for k = -1,
    a = 2 * m * m  is STOP.   Entries with i == j are never valid, so the
    number of usable row operations is 2 m (m - 1).
"""
import numpy as np


def num_actions(m):
    return 2 * m * m + 1


def encode_action(i, j, k, m):
    return (0 if k == 1 else 1) * m * m + i * m + j


def decode_action(a, m):
    """Return (i, j, k), or None for STOP."""
    if a == 2 * m * m:
        return None
    s, rem = divmod(int(a), m * m)
    i, j = divmod(rem, m)
    return i, j, (1 if s == 0 else -1)


def initial_state(B, m=None):
    """Plain array: A = I (padded with zero rows if m > N), Q = B."""
    B = np.asarray(B, dtype=np.int64)
    k, n = B.shape
    m = n if m is None else m
    A = np.zeros((m, n), dtype=np.int64)
    A[:n] = np.eye(n, dtype=np.int64)
    Q = np.zeros((k, m), dtype=np.int64)
    Q[:, :n] = B
    return A, Q


def transition(A, Q, i, j, k):
    assert i != j and k in (-1, 1)
    A = A.copy()
    Q = Q.copy()
    A[i, :] += k * A[j, :]
    Q[:, j] -= k * Q[:, i]
    return A, Q


def valid_action(A, Q, i, j, k, bound=1):
    if i == j:
        return False
    if np.abs(A[i, :] + k * A[j, :]).max() > bound:
        return False
    if np.abs(Q[:, j] - k * Q[:, i]).max() > bound:
        return False
    return True


def action_mask(A, Q, bound=1, allow_stop=True):
    m = A.shape[0]
    mask = np.zeros(num_actions(m), dtype=bool)
    for s, k in enumerate((1, -1)):
        for i in range(m):
            for j in range(m):
                mask[s * m * m + i * m + j] = valid_action(A, Q, i, j, k, bound)
    mask[-1] = allow_stop
    return mask


def cost_terms(A, Q):
    """(average update cost, average query cost)."""
    return np.count_nonzero(A) / A.shape[1], np.count_nonzero(Q) / Q.shape[0]


def cost(A, Q, alpha=0.5):
    cu, cq = cost_terms(A, Q)
    return alpha * cu + (1 - alpha) * cq


def worst_case(A, Q):
    """(max cells written by one update, max cells read by one query)."""
    return int(np.count_nonzero(A, axis=0).max()), int(np.count_nonzero(Q, axis=1).max())
