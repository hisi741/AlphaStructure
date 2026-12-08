"""Tests for the worst-case objective and the best-so-far reward.  Run:  python -m tests.test_extra"""
import numpy as np
import torch

from alphastructure import core, structures
from alphastructure.ppo import BestTracker
from alphastructure.problems import make_problem
from alphastructure.vec_env import VecAlphaStructure
from alphastructure.vec_env2 import VecAlphaStructureRedundant


def worst_cost(A, Q, alpha, tb):
    mu, mq = core.worst_case(A, Q)
    return max(mu, mq) + tb * core.cost(A, Q, alpha)


def test_worst_objective():
    gen = torch.Generator().manual_seed(0)
    for problem, n in [("range_sum", 6), ("rect_sum_2d", 4), ("cyclic_range_sum", 5)]:
        B = make_problem(problem, n).astype(np.int64)
        env = VecAlphaStructure(B, 6, alpha_grid=(0.5,), max_steps=3 * n, objective="worst", seed=2)
        best_seen = float("inf")
        for _ in range(10 * n):
            for e in range(env.E):
                A, Q = env.A[e].numpy().astype(np.int64), env.Q[e].numpy().astype(np.int64)
                assert abs(env.cost[e].item() - worst_cost(A, Q, 0.5, env.worst_tb)) < 1e-5
                best_seen = min(best_seen, env.cost[e].item())
            old = env.cost.clone()
            a = torch.multinomial(env.mask.float(), 1, generator=gen).squeeze(1)
            r, d = env.step(a)
            new = torch.where(d, env.last_final_cost, env.cost)
            assert torch.allclose(r, old - new, atol=1e-5)
            for e in np.flatnonzero(d.numpy()):
                A = env.last_final_A[e].numpy().astype(np.int64)
                Q = structures.solve_queries(A, B)
                assert abs(env.last_final_cost[e].item() - worst_cost(A, Q, 0.5, env.worst_tb)) < 1e-5
        c, mu, mq, A = env.best_for_alpha(0.5)
        Q = structures.solve_queries(A.astype(np.int64), B)
        assert core.worst_case(A, Q) == (int(mu), int(mq))
        assert abs(worst_cost(A.astype(np.int64), Q, 0.5, env.worst_tb) - c) < 1e-5
        assert c <= best_seen + 1e-6


def test_best_tracker():
    gen = torch.Generator().manual_seed(1)
    B = make_problem("range_sum", 5)
    for env in [VecAlphaStructure(B, 5, alpha_grid=(0.2, 0.8), max_steps=12, seed=3),
                VecAlphaStructureRedundant(B, 5, mem=8, alpha_grid=(0.2, 0.8), max_steps=12, seed=3)]:
        tr = BestTracker(env)
        ret = torch.zeros(env.E)
        start = env.cost.clone()
        lowest = env.cost.clone()
        for _ in range(60):
            a = torch.multinomial(env.mask.float(), 1, generator=gen).squeeze(1)
            _, d = env.step(a)
            reached = torch.where(d, env.last_final_cost, env.cost)
            lowest = torch.minimum(lowest, reached)
            r, ep_best, ep_A = tr.update(env, d)
            assert (r >= 0).all()
            ret += r
            for e in np.flatnonzero(d.numpy()):
                assert abs(ret[e] - (start[e] - lowest[e])) < 1e-5      # return = C_0 - min_t C_t
                assert abs(ep_best[e] - lowest[e]) < 1e-6
                if isinstance(env, VecAlphaStructure) and not isinstance(env, VecAlphaStructureRedundant):
                    A = ep_A[e].numpy().astype(np.int64)
                    Q = structures.solve_queries(A, B)
                    al = env.alpha_grid[env.last_alpha_idx[e]].item()
                    assert abs(core.cost(A, Q, al) - ep_best[e].item()) < 1e-5
            ret[d] = 0
            start = torch.where(d, env.cost, start)
            lowest = torch.where(d, env.cost, lowest)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
