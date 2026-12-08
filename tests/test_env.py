"""Correctness tests.  Run:  python -m tests.test_env   (from the Project4 folder)."""
import os

import numpy as np
import torch

from alphastructure import core, structures
from alphastructure.env import AlphaStructureEnv
from alphastructure.problems import PROBLEMS, make_problem, range_sum
from alphastructure.vec_env import VecAlphaStructure

DEVICE = os.environ.get("AS_TEST_DEVICE", "cpu")   # set to "cuda" to test the GPU path (TF32 on)


def test_fenwick_in_three_moves():
    n = 4
    B = range_sum(n)
    A, Q = core.initial_state(B)
    for i, j, k in [(1, 0, 1), (3, 2, 1), (3, 1, 1)]:
        assert core.valid_action(A, Q, i, j, k)
        A, Q = core.transition(A, Q, i, j, k)
        assert np.array_equal(Q @ A, B)
    assert np.array_equal(A, structures.fenwick(n))
    assert np.array_equal(Q, structures.solve_queries(structures.fenwick(n), B))
    # query costs of the table in the project description
    assert np.count_nonzero(Q, axis=1).tolist() == [1, 1, 2, 1, 2, 3, 2, 1, 2, 3]


def test_known_costs():
    # numbers of the cost simulator in the project description (N = 16, alpha = 0.5)
    n = 16
    B = range_sum(n)
    expect = {"array": (1.00, 6.00, 3.500), "prefix": (8.50, 1.88, 5.191), "fenwick": (3.00, 3.24, 3.118)}
    for name, (u, q, c) in expect.items():
        A = structures.KNOWN[name](n)
        Q = structures.solve_queries(A, B)
        cu, cq = core.cost_terms(A, Q)
        assert abs(cu - u) < 0.006 and abs(cq - q) < 0.006, (name, cu, cq)
        assert abs(core.cost(A, Q, 0.5) - c) < 0.0015, (name, core.cost(A, Q, 0.5))
    A = structures.fenwick(n)
    assert core.worst_case(A, structures.solve_queries(A, B)) == (5, 7)


def test_vec_matches_reference():
    rng = np.random.default_rng(0)
    for problem in PROBLEMS:
        for n in (4, 9):
            B = make_problem(problem, n).astype(np.int64)
            E = 6
            alphas = (0.1, 0.5, 0.9)
            if DEVICE != "cpu":
                torch.backends.cuda.matmul.allow_tf32 = True
            env = VecAlphaStructure(B, E, alpha_grid=alphas, max_steps=3 * n, device=DEVICE, seed=1)
            ref = [core.initial_state(B) for _ in range(E)]
            for step in range(8 * n):
                mask = env.mask.cpu().numpy()
                dcost = env.dcost.cpu().numpy()
                alpha = env.alpha.cpu().numpy().copy()
                acts = []
                for e in range(E):
                    A, Q = ref[e]
                    assert np.array_equal(env.A[e].cpu().numpy(), A)
                    assert np.array_equal(env.Q[e].cpu().numpy(), Q)
                    assert np.array_equal(Q @ A, B)
                    ref_mask = core.action_mask(A, Q)
                    assert np.array_equal(mask[e], ref_mask), (problem, n, step)
                    c0 = core.cost(A, Q, alpha[e])
                    assert abs(env.cost[e].item() - c0) < 1e-5
                    for a in np.flatnonzero(ref_mask[:-1]):
                        i, j, k = core.decode_action(a, n)
                        A2, Q2 = core.transition(A, Q, i, j, k)
                        assert abs(core.cost(A2, Q2, alpha[e]) - c0 - dcost[e, a]) < 1e-5
                    acts.append(rng.choice(np.flatnonzero(ref_mask)))
                acts = np.array(acts)
                old_t = env.t.cpu().numpy().copy()
                reward, done = env.step(torch.as_tensor(acts, device=DEVICE))
                for e in range(E):
                    A, Q = ref[e]
                    dec = core.decode_action(acts[e], n)
                    if dec is not None:
                        A2, Q2 = core.transition(A, Q, *dec)
                        r = core.cost(A, Q, alpha[e]) - core.cost(A2, Q2, alpha[e])
                    else:
                        A2, Q2, r = A, Q, 0.0
                    assert abs(reward[e].item() - r) < 1e-5
                    should_end = dec is None or old_t[e] + 1 >= env.max_steps
                    assert bool(done[e]) == should_end
                    if should_end:
                        assert abs(env.last_final_cost[e].item() - core.cost(A2, Q2, alpha[e])) < 1e-5
                        assert np.array_equal(env.last_final_A[e].cpu().numpy(), A2)
                        ref[e] = core.initial_state(B)
                    else:
                        ref[e] = (A2, Q2)
            # every archived matrix is a correct data structure with the recorded costs
            arc = env.archive()
            for nA, nQ, A in zip(arc["nnzA"], arc["nnzQ"], arc["A"]):
                Q = structures.solve_queries(A, B)
                assert np.count_nonzero(A) == nA and np.count_nonzero(Q) == nQ
                assert np.abs(Q).max() <= 1


def test_gym_env():
    env = AlphaStructureEnv(n=4, alpha=0.3)
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert abs(info["cost"] - 1.7) < 1e-9          # start cost of the demo game
    obs, r, term, trunc, info = env.step(core.encode_action(1, 0, 1, 4))
    assert abs(r - (-0.075)) < 1e-9 and not term   # first move of the demo game
    total = r
    rng = np.random.default_rng(0)
    while not term:
        a = rng.choice(np.flatnonzero(env.action_masks()[:-1]))
        obs, r, term, trunc, info = env.step(a)
        total += r
    assert abs(total - (1.7 - info["cost"])) < 1e-9  # return = C_0 - C_T
    assert env.t == 16


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
