"""Masked PPO for the batched AlphaStructure game (single file, CleanRL style)."""
import json
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn as nn

from .problems import make_problem
from .vec_env import VecAlphaStructure
from .vec_env2 import VecAlphaStructureRedundant

NEG = -1e9


@dataclass
class Config:
    problem: str = "range_sum"
    n: int = 8
    alphas: tuple = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    max_steps: int = 0              # 0 -> 4 * n
    allow_stop: bool = True
    mem: int = 0                    # memory cells M; 0 or n -> stage 1 (M = N), > n -> stage 2
    lam: float = 0.0                # stage 2: penalty per extra non-empty cell (in units of 1/N)
    objective: str = "avg"          # "avg" (section 4.1) or "worst" (section 4.3, stage 1 only)
    reward_mode: str = "final"      # "final": r = C_t - C_{t+1};  "best": r = improvement of the best
                                    # cost seen so far in the episode (section 5.7); the gap between the
                                    # current and the best cost is added to the state
    # PPO
    num_envs: int = 2048
    rollout: int = 0                # 0 -> max_steps
    total_steps: int = 20_000_000
    lr: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatches: int = 8
    ent_coef: float = 0.01
    ent_coef_final: float = -1.0    # >= 0 -> linear anneal of the entropy bonus
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    reward_scale: float = 1.0
    # network
    hidden: tuple = (256, 256)
    lookahead: bool = False         # feed the one-step cost change of every action
    # misc
    seed: int = 0
    device: str = "cuda"
    out: str = ""
    eval_samples: int = 4096
    log_every: int = 10

    def resolve(self):
        if self.max_steps <= 0:
            self.max_steps = 4 * self.n
        if self.rollout <= 0:
            self.rollout = self.max_steps
        return self


def mlp(sizes, out_dim, out_gain):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        lin = nn.Linear(a, b)
        nn.init.orthogonal_(lin.weight, 2 ** 0.5)
        nn.init.zeros_(lin.bias)
        layers += [lin, nn.ReLU()]
    head = nn.Linear(sizes[-1], out_dim)
    nn.init.orthogonal_(head.weight, out_gain)
    nn.init.zeros_(head.bias)
    layers.append(head)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Separate MLPs for policy and value on the flattened (A, Q, alpha, t)."""

    def __init__(self, obs_int_dim, obs_float_dim, n_actions, hidden=(256, 256), lookahead=False):
        super().__init__()
        self.lookahead = lookahead
        d = obs_int_dim + obs_float_dim + (n_actions if lookahead else 0)
        self.actor = mlp([d, *hidden], n_actions, 0.01)
        self.critic = mlp([d, *hidden], 1, 1.0)

    def features(self, obs_int, obs_float, mask, dcost):
        parts = [obs_int.float(), obs_float]
        if self.lookahead:
            parts.append(torch.where(mask, dcost, torch.zeros_like(dcost)))
        return torch.cat(parts, dim=1)

    def forward(self, obs_int, obs_float, mask, dcost=None):
        x = self.features(obs_int, obs_float, mask, dcost)
        logits = self.actor(x).masked_fill(~mask, NEG)
        return torch.log_softmax(logits, dim=1), self.critic(x).squeeze(1)

    @torch.no_grad()
    def act(self, obs_int, obs_float, mask, dcost=None, greedy=False):
        logp, value = self.forward(obs_int, obs_float, mask, dcost)
        if greedy:
            a = logp.argmax(1)
        else:
            a = torch.multinomial(logp.exp(), 1).squeeze(1)
        return a, logp.gather(1, a[:, None]).squeeze(1), value


def make_env(B, num_envs, alpha_grid, max_steps=None, device="cpu", allow_stop=True, seed=0, mem=0, lam=0.0,
             objective="avg"):
    """Stage 1 game (M = N) or, if mem > N, the redundant-memory game with the query planner."""
    n = np.asarray(B).shape[1]
    if mem and mem > n:
        assert objective == "avg", "the worst-case objective is only implemented for M = N"
        return VecAlphaStructureRedundant(B, num_envs, mem=mem, alpha_grid=alpha_grid, max_steps=max_steps,
                                          device=device, allow_stop=allow_stop, seed=seed, lam=lam)
    return VecAlphaStructure(B, num_envs, alpha_grid=alpha_grid, max_steps=max_steps, device=device,
                             allow_stop=allow_stop, seed=seed, objective=objective)


class BestTracker:
    """Best cost (and structure) seen so far in the running episode of every env,
    for reward_mode = "best".  With gamma = 1 the return is C_0 - min_t C_t."""

    def __init__(self, env):
        self.best = env.cost.clone()
        self.best_A = env.A.clone()

    def obs(self, env):
        return torch.cat([env.obs_float(), (env.cost - self.best)[:, None]], dim=1)

    def update(self, env, done):
        """Call right after env.step.  Returns (reward, best cost of each episode that
        just ended, its structure)."""
        new_c = torch.where(done, env.last_final_cost, env.cost)          # cost of the state just reached
        cur_A = torch.where(done[:, None, None], env.last_final_A, env.A)
        reward = (self.best - new_c).clamp(min=0)
        improved = new_c < self.best
        self.best = torch.minimum(self.best, new_c)
        self.best_A = torch.where(improved[:, None, None], cur_A, self.best_A)
        ep_best, ep_best_A = self.best.clone(), self.best_A.clone()
        self.best = torch.where(done, env.cost, self.best)                 # new episodes start here
        self.best_A = torch.where(done[:, None, None], env.A, self.best_A)
        return reward, ep_best, ep_best_A


def _obs_float(env, tracker):
    return env.obs_float() if tracker is None else tracker.obs(env)


@torch.no_grad()
def play_episodes(model, B, alpha, num_envs, max_steps, device, greedy=False, allow_stop=True, seed=0,
                  mem=0, lam=0.0, objective="avg", reward_mode="final"):
    """Play one episode in each of `num_envs` games with a fixed alpha.
    Returns (final costs, final matrices, env) -- env carries the discovery archive.
    With reward_mode = "best" the result of an episode is the best structure it visited."""
    env = make_env(B, num_envs, (alpha,), max_steps, device, allow_stop, seed, mem, lam, objective)
    tracker = BestTracker(env) if reward_mode == "best" else None
    finished = torch.zeros(num_envs, dtype=torch.bool, device=device)
    final_cost = torch.zeros(num_envs, device=device)
    final_A = env.A.clone()
    torch.manual_seed(seed)
    for _ in range(max_steps):
        a, _, _ = model.act(env.obs_int(), _obs_float(env, tracker), env.mask, env.dcost, greedy=greedy)
        _, done = env.step(a)
        new = done & ~finished
        if tracker is None:
            final_cost[new] = env.last_final_cost[new]
            final_A[new] = env.last_final_A[new]
        else:
            _, ep_best, ep_best_A = tracker.update(env, done)
            final_cost[new] = ep_best[new]
            final_A[new] = ep_best_A[new]
        finished |= done
        if finished.all():
            break
    return final_cost, final_A, env


@torch.no_grad()
def evaluate(model, B, cfg, alphas=None, samples=None):
    """Greedy episode and best of `samples` sampled episodes for every alpha."""
    out = {}
    samples = samples or cfg.eval_samples
    for alpha in (alphas or cfg.alphas):
        kw = dict(allow_stop=cfg.allow_stop, mem=cfg.mem, lam=cfg.lam, objective=cfg.objective,
                  reward_mode=cfg.reward_mode)
        g_cost, g_A, g_env = play_episodes(model, B, alpha, 1, cfg.max_steps, cfg.device, greedy=True, **kw)
        s_cost, s_A, _ = play_episodes(model, B, alpha, samples, cfg.max_steps, cfg.device,
                                       seed=cfg.seed + 1, **kw)
        b = int(s_cost.argmin())
        out[f"{alpha:g}"] = {
            "greedy_cost": float(g_cost[0]),
            "greedy_A": g_A[0].cpu().numpy().tolist(),
            "sample_mean": float(s_cost.mean()),
            "sample_best": float(s_cost[b]),
            "sample_best_A": s_A[b].cpu().numpy().tolist(),
        }
        if hasattr(g_env, "last_final_Q") and cfg.reward_mode == "final":   # stage 2: query plans of the greedy episode
            out[f"{alpha:g}"]["greedy_Q"] = g_env.last_final_Q[0, :g_env.K].cpu().numpy().tolist()
    return out


def train(cfg: Config):
    cfg.resolve()
    # TF32 speeds up the MLPs; the env's Gram matrices stay exact (products of 0 / +-1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = cfg.device
    B = make_problem(cfg.problem, cfg.n)
    env = make_env(B, cfg.num_envs, cfg.alphas, cfg.max_steps, dev, cfg.allow_stop, cfg.seed, cfg.mem, cfg.lam,
                   cfg.objective)
    tracker = BestTracker(env) if cfg.reward_mode == "best" else None
    obs_float_dim = env.obs_float_dim + (1 if tracker is not None else 0)
    model = ActorCritic(env.obs_int_dim, obs_float_dim, env.n_actions, cfg.hidden, cfg.lookahead).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    T, E = cfg.rollout, cfg.num_envs
    batch = T * E
    n_iters = max(1, cfg.total_steps // batch)
    mb_size = batch // cfg.minibatches

    obs_i = torch.zeros((T, E, env.obs_int_dim), dtype=torch.int8, device=dev)
    obs_f = torch.zeros((T, E, obs_float_dim), device=dev)
    masks = torch.zeros((T, E, env.n_actions), dtype=torch.bool, device=dev)
    dcosts = torch.zeros((T, E, env.n_actions), device=dev) if cfg.lookahead else None
    actions = torch.zeros((T, E), dtype=torch.long, device=dev)
    logps = torch.zeros((T, E), device=dev)
    rewards = torch.zeros((T, E), device=dev)
    dones = torch.zeros((T, E), device=dev)
    values = torch.zeros((T, E), device=dev)

    if cfg.out:
        os.makedirs(cfg.out, exist_ok=True)
        with open(os.path.join(cfg.out, "config.json"), "w") as f:
            json.dump(asdict(cfg), f, indent=1)
        log_f = open(os.path.join(cfg.out, "log.jsonl"), "w")
    t0 = time.time()
    # running statistics of finished episodes per alpha
    ep_cost_sum = torch.zeros(len(cfg.alphas), device=dev)
    ep_count = torch.zeros(len(cfg.alphas), device=dev)
    ep_len_sum = torch.zeros((), device=dev)

    for it in range(1, n_iters + 1):
        frac = (it - 1) / n_iters
        if cfg.anneal_lr:
            opt.param_groups[0]["lr"] = cfg.lr * (1 - frac)
        ent_coef = cfg.ent_coef
        if cfg.ent_coef_final >= 0:
            ent_coef = cfg.ent_coef + (cfg.ent_coef_final - cfg.ent_coef) * frac

        # ------------------------------------------------------------ rollout
        for t in range(T):
            oi, of, mk = env.obs_int(), _obs_float(env, tracker), env.mask
            dc = env.dcost if cfg.lookahead else None
            a, lp, v = model.act(oi, of, mk, dc)
            obs_i[t], obs_f[t], masks[t] = oi, of, mk
            if cfg.lookahead:
                dcosts[t] = dc
            actions[t], logps[t], values[t] = a, lp, v
            r, d = env.step(a)
            ep_result = env.last_final_cost
            if tracker is not None:
                r, ep_result, _ = tracker.update(env, d)
            rewards[t] = r * cfg.reward_scale
            dones[t] = d.float()
            df = dones[t]
            ep_cost_sum.index_add_(0, env.last_alpha_idx, ep_result.nan_to_num(0.0) * df)
            ep_count.index_add_(0, env.last_alpha_idx, df)
            ep_len_sum += (env.last_len * d).sum()

        # ---------------------------------------------------------------- GAE
        with torch.no_grad():
            _, next_v = model.forward(env.obs_int(), _obs_float(env, tracker), env.mask,
                                      env.dcost if cfg.lookahead else None)
            adv = torch.zeros_like(rewards)
            last = torch.zeros(E, device=dev)
            for t in reversed(range(T)):
                nv = next_v if t == T - 1 else values[t + 1]
                nonterm = 1.0 - dones[t]
                delta = rewards[t] + cfg.gamma * nv * nonterm - values[t]
                last = delta + cfg.gamma * cfg.gae_lambda * nonterm * last
                adv[t] = last
            returns = adv + values

        # ------------------------------------------------------------- update
        b_oi = obs_i.reshape(batch, -1)
        b_of = obs_f.reshape(batch, -1)
        b_mk = masks.reshape(batch, -1)
        b_dc = dcosts.reshape(batch, -1) if cfg.lookahead else None
        b_a, b_lp = actions.reshape(batch), logps.reshape(batch)
        b_adv, b_ret = adv.reshape(batch), returns.reshape(batch)
        for _ in range(cfg.epochs):
            perm = torch.randperm(batch, device=dev)
            for s in range(0, batch - mb_size + 1, mb_size):
                idx = perm[s:s + mb_size]
                logp_all, v = model.forward(b_oi[idx], b_of[idx], b_mk[idx],
                                            b_dc[idx] if cfg.lookahead else None)
                lp = logp_all.gather(1, b_a[idx][:, None]).squeeze(1)
                ratio = (lp - b_lp[idx]).exp()
                a_ = b_adv[idx]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pg = -torch.min(ratio * a_, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a_).mean()
                vloss = 0.5 * (v - b_ret[idx]).pow(2).mean()
                entropy = -(logp_all.exp() * logp_all).sum(1).mean()
                loss = pg + cfg.vf_coef * vloss - ent_coef * entropy
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()

        # ---------------------------------------------------------------- log
        if it % cfg.log_every == 0 or it == n_iters:
            n_ep = float(ep_count.sum())
            mean_cost = (ep_cost_sum / ep_count.clamp(min=1)).cpu().numpy()
            rec = {
                "iter": it, "steps": it * batch, "time": time.time() - t0,
                "sps": it * batch / (time.time() - t0),
                "ep_len": float(ep_len_sum) / max(n_ep, 1),
                "entropy": float(entropy), "vloss": float(vloss),
                "mean_final_cost": {f"{a:g}": float(c) for a, c in zip(cfg.alphas, mean_cost)},
                "archive_best": {f"{a:g}": env.best_for_alpha(a)[0] for a in cfg.alphas},
            }
            ep_cost_sum.zero_()
            ep_count.zero_()
            ep_len_sum.zero_()
            if cfg.out:
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
            mid = f"{cfg.alphas[len(cfg.alphas) // 2]:g}"
            print(f"it {it}/{n_iters} steps {rec['steps']:.3g} sps {rec['sps']:.0f} len {rec['ep_len']:.1f} "
                  f"ent {rec['entropy']:.3f} cost@{mid} {rec['mean_final_cost'][mid]:.4f} "
                  f"best@{mid} {rec['archive_best'][mid]:.4f}", flush=True)

    result = {"eval": evaluate(model, B, cfg), "train_time": time.time() - t0,
              "train_steps": n_iters * batch,
              "archive_best": {f"{a:g}": env.best_for_alpha(a)[0] for a in cfg.alphas}}
    if cfg.out:
        log_f.close()
        torch.save(model.state_dict(), os.path.join(cfg.out, "model.pt"))
        np.savez_compressed(os.path.join(cfg.out, "archive.npz"), **env.archive())
        with open(os.path.join(cfg.out, "result.json"), "w") as f:
            json.dump(result, f)
    return model, env, result
