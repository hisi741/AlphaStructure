"""Tests for the redundant-memory game (stage 2).  Run:  python -m tests.test_env2"""
import numpy as np
import torch

from alphastructure import core
from alphastructure.problems import make_problem, range_sum
from alphastructure.vec_env2 import VecAlphaStructureRedundant


def check_invariants(env, B):
    K, N, R = env.K, env.N, env.R
    A = env.A.numpy().astype(np.int64)
    X = env.Q.numpy().astype(np.int64)
    for e in range(env.E):
        Q, V = X[e, :K], X[e, K:]
        assert np.array_equal(Q @ A[e], B), "query plans are wrong"
        assert not (V @ A[e]).any(), "dependency is not a dependency"
        assert np.linalg.matrix_rank(V) == R, "dependencies lost independence"
        assert np.abs(X[e]).max() <= 1 and np.abs(A[e]).max() <= 1
        c = env.alpha[e].item() * np.count_nonzero(A[e]) / N + (1 - env.alpha[e].item()) * np.count_nonzero(Q) / K
        c += env.lam * (np.count_nonzero(np.abs(A[e]).sum(1)) - N) / N
        assert abs(c - env.cost[e].item()) < 1e-5


def test_segment_tree():
    n = 4
    B = range_sum(n).astype(np.int64)
    env = VecAlphaStructureRedundant(B, 1, mem=8, alpha_grid=(0.5,), max_steps=100)
    m = env.M
    # y5 = y1 + y2, y6 = y3 + y4, y7 = y5 + y6  (0-indexed cells 4, 5, 6)
    for i, j in [(4, 0), (4, 1), (5, 2), (5, 3), (6, 4), (6, 5)]:
        a = core.encode_action(i, j, 1, m)
        assert env.mask[0, a]
        env.step(torch.tensor([a]))
        check_invariants(env, B)
    A = env.A[0].numpy()
    assert A[4].tolist() == [1, 1, 0, 0] and A[5].tolist() == [0, 0, 1, 1] and A[6].tolist() == [1, 1, 1, 1]
    Q = env.Q[0, :env.K].numpy()
    per_query = np.count_nonzero(Q, axis=1)
    # [1,1] [1,2] [1,3] [1,4] [2,2] [2,3] [2,4] [3,3] [3,4] [4,4]
    assert per_query.tolist() == [1, 1, 2, 1, 1, 2, 2, 1, 1, 1], per_query
    assert np.count_nonzero(A) == 12


def test_random_play():
    gen = torch.Generator().manual_seed(0)
    for problem, n in [("range_sum", 4), ("range_sum", 6), ("cyclic_range_sum", 5), ("rect_sum_2d", 4)]:
        B = make_problem(problem, n).astype(np.int64)
        env = VecAlphaStructureRedundant(B, 8, alpha_grid=(0.2, 0.5, 0.8), max_steps=5 * n, seed=3, lam=0.05)
        for _ in range(12 * n):
            check_invariants(env, B)
            old = env.cost.clone()
            a = torch.multinomial(env.mask.float(), 1, generator=gen).squeeze(1)
            stop = a == env.stop_idx
            t_before = env.t.clone()
            r, d = env.step(a)
            ended = stop | (t_before + 1 >= env.max_steps)
            assert torch.equal(d, ended)
            new = torch.where(d, env.last_final_cost, env.cost)
            assert torch.allclose(r, old - new, atol=1e-5)
        arc = env.archive()
        for nA, nQ, A, Q in zip(arc["nnzA"], arc["nnzQ"], arc["A"], arc["Q"]):
            assert np.array_equal(Q.astype(np.int64) @ A.astype(np.int64), B)
            assert np.count_nonzero(A) == nA and np.count_nonzero(Q) == nQ


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
