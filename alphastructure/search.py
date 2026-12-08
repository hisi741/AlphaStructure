"""Non-learning search baselines on the same game (batched on the torch device).

Every function returns the VecAlphaStructure it used; its discovery archive
(`best_for_alpha`, `archive`) holds the best structures the search visited, and
`total_steps` the number of game steps it spent.
"""
import torch

from .vec_env import VecAlphaStructure
from .vec_env2 import VecAlphaStructureRedundant


def _make(B, num_envs, alpha, device, seed, max_steps=None, mem=0, lam=0.0, objective="avg", init=None):
    """init = (A, Q): start (and restart) from this structure instead of the plain array (stage 1 only)."""
    n = B.shape[1]
    if mem and mem > n:
        assert objective == "avg" and init is None
        return VecAlphaStructureRedundant(B, num_envs, mem=mem, alpha_grid=(alpha,), max_steps=max_steps,
                                          device=device, allow_stop=False, seed=seed, lam=lam)
    env = VecAlphaStructure(B, num_envs, alpha_grid=(alpha,), max_steps=max_steps, device=device,
                            allow_stop=False, seed=seed, objective=objective)
    if init is not None:
        env.A0 = torch.as_tensor(init[0], dtype=torch.int8, device=device)
        env.Q0 = torch.as_tensor(init[1], dtype=torch.int8, device=device)
        env.reset_all()
        env._update_archive(env.nnzA, env.nnzQ)
        env._track_worst(env.cost)
    return env


def _uniform_valid(env, gen):
    w = env.mask.float()
    w[:, -1] = 1e-6          # STOP = "do nothing"; only chosen when nothing else is valid
    return torch.multinomial(w, 1, generator=gen).squeeze(1)


def random_search(B, alpha, num_envs, episodes, device, max_steps=None, seed=0, mem=0, lam=0.0, objective="avg"):
    """Uniformly random valid moves, restarting from the plain array every 4N steps."""
    env = _make(B, num_envs, alpha, device, seed, max_steps, mem, lam, objective)
    gen = torch.Generator(device=device).manual_seed(seed)
    for _ in range(episodes * env.max_steps):
        env.step(_uniform_valid(env, gen))
    return env


def greedy_descent(B, alpha, num_envs, device, max_moves=None, seed=0, mem=0, lam=0.0, init=None):
    """Steepest descent with random tie-breaking, from the plain array, until no
    move lowers the cost.  `num_envs` independent runs (they differ only by ties).
    Uses the one-step change of the average cost, so it is only defined for objective "avg"."""
    env = _make(B, num_envs, alpha, device, seed, None, mem, lam, init=init)
    gen = torch.Generator(device=device).manual_seed(seed)
    for _ in range(max_moves or 20 * env.N):
        d = torch.where(env.mask, env.dcost, torch.full_like(env.dcost, float("inf")))
        d[:, -1] = float("inf")
        best = d.min(1, keepdim=True).values
        improving = best.squeeze(1) < -1e-7
        if not improving.any():
            break
        ties = (d <= best + 1e-7).float()
        a = torch.multinomial(ties, 1, generator=gen).squeeze(1)
        a = torch.where(improving, a, torch.full_like(a, env.stop_idx))
        env.apply(a)
    return env


def simulated_annealing(B, alpha, chains, steps, device, t_start=0.3, t_end=0.003, seed=0, mem=0, lam=0.0,
                        objective="avg", init=None):
    """Metropolis search over the row-operation graph: propose a uniformly random
    valid move, accept with probability min(1, exp(-dcost / T)), T decays geometrically.

    Stage 1 with the average cost: the cost change of the proposal is known in
    advance (env.dcost).  Stage 2 (query planner) and the worst-case objective:
    the move is applied and, if rejected, the previous state is restored."""
    env = _make(B, chains, alpha, device, seed, None, mem, lam, objective, init=init)
    exact_delta = not isinstance(env, VecAlphaStructureRedundant) and objective == "avg"
    gen = torch.Generator(device=device).manual_seed(seed)
    for s in range(steps):
        temp = t_start * (t_end / t_start) ** (s / max(1, steps - 1))
        a = _uniform_valid(env, gen)
        u = torch.rand(chains, device=device, generator=gen)
        if exact_delta:
            d = env.dcost.gather(1, a[:, None]).squeeze(1)
            accept = (d <= 0) | (u < torch.exp(-d / temp))
            env.apply(torch.where(accept, a, torch.full_like(a, env.stop_idx)))
        else:
            A0, Q0, c0 = env.A.clone(), env.Q.clone(), env.cost
            env.apply(a)                      # also records the visited state in the archive
            d = env.cost - c0
            accept = (d <= 0) | (u < torch.exp(-d / temp))
            keep = accept[:, None, None]
            env.A = torch.where(keep, env.A, A0)
            env.Q = torch.where(keep, env.Q, Q0)
            env._refresh()
    return env
