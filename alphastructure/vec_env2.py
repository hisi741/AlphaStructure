"""Stage 2: redundant memory (M > N cells), e.g. segment trees and sqrt decomposition.

State
    A  (M x N)  memory layout, y = A x.  Starts as [I; 0] (the plain array plus M - N empty cells).
    Q  (K x M)  query plans, Q A = B.     Starts as [B 0].
    V  (R x M)  R = M - N independent linear dependencies between cells, V A = 0.
                Starts as [0 I] ("every spare cell is zero").
Agent action (same as stage 1):  y_i <- y_i + k y_j, i.e.
    A[i] += k A[j];   Q[:, j] -= k Q[:, i];   V[:, j] -= k V[:, i]
which keeps Q A = B and V A = 0.

With redundant cells a query has many correct plans.  Choosing among them is done
by a deterministic query planner that is part of the environment transition:
after every action
    1. each dependency is simplified with the others (V_r <- V_r +- V_s when that
       makes V_r sparser; lower-index sources, then higher-index sources, so the
       set stays independent),
    2. each query plan is rewritten  Q_j <- Q_j +- V_r  whenever that makes it
       sparser (the "Query Rewrite Action" of the project description, applied greedily).
Both keep all entries in {-1, 0, 1}.  Example: after y_5 <- y_1 + y_2 the
dependency is y_5 - y_1 - y_2 = 0 and every plan containing y_1 + y_2 switches to y_5.

Cost = alpha * nnz(A) / N + (1 - alpha) * nnz(Q) / K + lam * (#non-empty cells - N) / N.
"""
import numpy as np
import torch

from .vec_env import _BIG, VecAlphaStructure


class VecAlphaStructureRedundant(VecAlphaStructure):
    def __init__(self, B, num_envs, mem=None, alpha_grid=(0.5,), max_steps=None, device="cpu",
                 allow_stop=True, seed=0, track_archive=True, lam=0.0, rewrite_passes=2):
        B = torch.as_tensor(np.asarray(B), dtype=torch.int8, device=device)
        self.B = B
        self.K, self.N = B.shape
        self.M = mem or 2 * self.N
        self.R = self.M - self.N
        assert self.R > 0
        self.lam = lam
        self.objective = "avg"                 # the "worst" objective is only implemented for M = N
        self.worst_tb = 0.0
        self.wbest = (float("inf"), 0, 0, None)
        self.rewrite_passes = rewrite_passes
        self.E = num_envs
        self.device = torch.device(device)
        self.max_steps = max_steps or 4 * self.N
        self.allow_stop = allow_stop
        self.alpha_grid = torch.tensor(list(alpha_grid), dtype=torch.float32, device=device)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)
        m, K, R, N = self.M, self.K, self.R, self.N
        self.n_actions = 2 * m * m + 1
        self.stop_idx = 2 * m * m
        self.obs_int_dim = m * N + (K + R) * m
        self.obs_float_dim = 2
        self.A0 = torch.zeros((m, N), dtype=torch.int8, device=device)
        self.A0[:N] = torch.eye(N, dtype=torch.int8, device=device)
        # self.Q holds the K query plans followed by the R dependencies
        self.Q0 = torch.zeros((K + R, m), dtype=torch.int8, device=device)
        self.Q0[:K, :N] = B
        self.Q0[K:, N:] = torch.eye(R, dtype=torch.int8, device=device)
        self._ar = torch.arange(num_envs, device=device)
        self._offdiag = ~torch.eye(m, dtype=torch.bool, device=device)
        self._lower = torch.tril(torch.ones((R, R), dtype=torch.bool, device=device), -1)   # source index < target
        self._upper = self._lower.T

        self.A = self.A0.repeat(num_envs, 1, 1)
        self.Q = self.Q0.repeat(num_envs, 1, 1)
        self.t = torch.zeros(num_envs, dtype=torch.int32, device=device)
        self._sample_alpha()
        self.last_final_cost = torch.full((num_envs,), float("nan"), device=device)
        self.last_final_A = self.A.clone()
        self.last_final_Q = self.Q.clone()
        self.last_len = torch.zeros(num_envs, dtype=torch.int32, device=device)

        self.track_archive = track_archive
        self.arch_size = m * N + 1
        self.arch_nnzq = torch.full((self.arch_size,), _BIG, dtype=torch.int64, device=device)
        self.arch_A = torch.zeros((self.arch_size, m, N), dtype=torch.int8, device=device)
        self.arch_Q = torch.zeros((self.arch_size, K + R, m), dtype=torch.int8, device=device)
        self.total_steps = 0
        self._refresh()
        self._update_archive(self.nnzA, self.nnzQ)

    # ----------------------------------------------------------------- costs
    def _cost(self, nnzA, nnzQ, active=None):
        c = self.alpha * nnzA / self.N + (1 - self.alpha) * nnzQ / self.K
        if self.lam:
            active = self.active if active is None else active
            c = c + self.lam * (active - self.N) / self.N
        return c

    def _refresh(self):
        K = self.K
        Af, Xf = self.A.float(), self.Q.float()
        Aa, Xa = Af.abs(), Xf.abs()
        PA = Af @ Af.transpose(1, 2)
        CA = Aa @ Aa.transpose(1, 2)
        SA, OA = (CA + PA) * 0.5, (CA - PA) * 0.5
        Qf, Qa, Vf, Va = Xf[:, :K], Xa[:, :K], Xf[:, K:], Xa[:, K:]
        PQ = Qf.transpose(1, 2) @ Qf
        CQ = Qa.transpose(1, 2) @ Qa
        PV = Vf.transpose(1, 2) @ Vf
        CV = Va.transpose(1, 2) @ Va
        SQ, OQ = (CQ + PQ) * 0.5, (CQ - PQ) * 0.5          # query plans only (cost)
        SX, OX = SQ + (CV + PV) * 0.5, OQ + (CV - PV) * 0.5  # plans + dependencies (bounds)
        row_nnz = Aa.sum(2)
        col_nnz = Qa.sum(1)
        self.nnzA = row_nnz.sum(1)
        self.nnzQ = col_nnz.sum(1)
        self.active = (row_nnz > 0).float().sum(1)
        self.cost = self._cost(self.nnzA, self.nnzQ)

        od = self._offdiag
        E = self.E
        mm = self.M * self.M
        mask = torch.empty((E, self.n_actions), dtype=torch.bool, device=self.device)
        mask[:, :mm] = ((SA == 0) & (OX == 0) & od).reshape(E, mm)
        mask[:, mm:2 * mm] = ((OA == 0) & (SX == 0) & od).reshape(E, mm)
        mask[:, -1] = self.allow_stop
        self.mask = mask

        # one-step cost change of the row operation itself (before the planner runs)
        dA = torch.zeros((E, self.n_actions), device=self.device)
        dQ = torch.zeros((E, self.n_actions), device=self.device)
        dA[:, :mm] = (row_nnz[:, None, :] - 2 * OA).reshape(E, mm)
        dA[:, mm:2 * mm] = (row_nnz[:, None, :] - 2 * SA).reshape(E, mm)
        dQ[:, :mm] = (col_nnz[:, :, None] - 2 * SQ).reshape(E, mm)
        dQ[:, mm:2 * mm] = (col_nnz[:, :, None] - 2 * OQ).reshape(E, mm)
        self.dA, self.dQ = dA, dQ
        a = self.alpha[:, None]
        self.dcost = a * dA / self.N + (1 - a) * dQ / self.K

    # --------------------------------------------------------------- planner
    @staticmethod
    def _best_rewrite(T, V, allowed=None):
        """For every target row T[e, t] find the dependency V[e, r] and sign s that
        minimise nnz(T + s V) while staying in {-1, 0, 1}.  Returns the new rows."""
        Tf, Vf = T.float(), V.float()
        VfT = Vf.transpose(1, 2)
        P = Tf @ VfT                                   # same-sign minus opposite-sign overlaps
        C = Tf.abs() @ VfT.abs()                       # all overlaps
        S, O = (C + P) * 0.5, (C - P) * 0.5
        nv = Vf.abs().sum(2)[:, None, :]               # (E, 1, R)
        inf = torch.full_like(S, float("inf"))
        d_plus = torch.where(S == 0, nv - 2 * O, inf)  # T + V: opposite-sign overlaps cancel
        d_minus = torch.where(O == 0, nv - 2 * S, inf)  # T - V: same-sign overlaps cancel
        if allowed is not None:
            d_plus = torch.where(allowed, d_plus, inf)
            d_minus = torch.where(allowed, d_minus, inf)
        d = torch.cat([d_plus, d_minus], dim=2)        # (E, T, 2R)
        best, arg = d.min(2)
        R = V.shape[1]
        r = arg % R
        sign = torch.where(arg < R, 1, -1).to(torch.int8) * (best < 0).to(torch.int8)
        src = torch.gather(V, 1, r[:, :, None].expand(-1, -1, V.shape[2]))
        return T + sign[:, :, None] * src

    def _plan(self):
        K = self.K
        for _ in range(self.rewrite_passes):
            V = self.Q[:, K:]
            V = self._best_rewrite(V, V, self._lower)
            V = self._best_rewrite(V, V, self._upper)
            self.Q[:, K:] = V
            self.Q[:, :K] = self._best_rewrite(self.Q[:, :K], V)

    # ------------------------------------------------------------------ step
    def _count(self):
        nA = (self.A != 0).sum((1, 2)).float()
        nQ = (self.Q[:, :self.K] != 0).sum((1, 2)).float()
        active = (self.A != 0).any(2).sum(1).float()
        return nA, nQ, active

    def apply(self, actions):
        self._apply_ops(actions)
        self._plan()
        self.total_steps += self.E
        self._refresh()
        self._update_archive(self.nnzA, self.nnzQ)

    def step(self, actions):
        old_cost = self.cost
        act = self._apply_ops(actions)
        self._plan()
        nA, nQ, active = self._count()
        new_cost = self._cost(nA, nQ, active)
        reward = old_cost - new_cost
        self.t += 1
        self.total_steps += self.E
        self._update_archive(nA, nQ)
        done = (~act) | (self.t >= self.max_steps)
        d3 = done[:, None, None]
        self.last_final_cost = torch.where(done, new_cost, self.last_final_cost)
        self.last_final_A = torch.where(d3, self.A, self.last_final_A)
        self.last_final_Q = torch.where(d3, self.Q, self.last_final_Q)
        self.last_len = torch.where(done, self.t, self.last_len)
        self.last_alpha_idx = self.alpha_idx.clone()
        self.A = torch.where(d3, self.A0, self.A)
        self.Q = torch.where(d3, self.Q0, self.Q)
        self.t = torch.where(done, torch.zeros_like(self.t), self.t)
        if len(self.alpha_grid) > 1:
            g = torch.randint(len(self.alpha_grid), (self.E,), device=self.device, generator=self.gen)
            self.alpha_idx = torch.where(done, g, self.alpha_idx)
            self.alpha = self.alpha_grid[self.alpha_idx]
        self._refresh()
        return reward, done

    # --------------------------------------------------------------- archive
    def _update_archive(self, nnzA, nnzQ):
        if not self.track_archive:
            return
        val = nnzQ.long() * self.E + self._ar
        cur = torch.full((self.arch_size,), _BIG * self.E, dtype=torch.int64, device=self.device)
        cur.scatter_reduce_(0, nnzA.long(), val, reduce="amin")
        cur_q = cur // self.E
        improved = cur_q < self.arch_nnzq
        env = cur % self.E
        self.arch_nnzq = torch.where(improved, cur_q, self.arch_nnzq)
        self.arch_A = torch.where(improved[:, None, None], self.A[env], self.arch_A)
        self.arch_Q = torch.where(improved[:, None, None], self.Q[env], self.arch_Q)

    def merge_archive(self, other):
        better = other.arch_nnzq < self.arch_nnzq
        self.arch_nnzq[better] = other.arch_nnzq[better]
        self.arch_A[better] = other.arch_A[better]
        self.arch_Q[better] = other.arch_Q[better]

    def archive(self):
        seen = (self.arch_nnzq < _BIG).nonzero().flatten()
        return {
            "nnzA": seen.cpu().numpy(),
            "nnzQ": self.arch_nnzq[seen].cpu().numpy(),
            "A": self.arch_A[seen].cpu().numpy(),
            "Q": self.arch_Q[seen][:, :self.K].cpu().numpy(),
            "N": self.N, "K": self.K, "M": self.M,
        }

    def _best_index(self, arc, alpha):
        cu = arc["nnzA"] / self.N
        cq = arc["nnzQ"] / self.K
        active = (arc["A"] != 0).any(2).sum(1)
        c = alpha * cu + (1 - alpha) * cq + self.lam * (active - self.N) / self.N
        b = int(np.argmin(c))
        return b, float(c[b]), float(cu[b]), float(cq[b])

    def best_for_alpha(self, alpha):
        """(cost, cu, cq, A) of the best archived structure for a given alpha
        (the memory penalty `lam` is included in cost)."""
        arc = self.archive()
        b, c, cu, cq = self._best_index(arc, alpha)
        return c, cu, cq, arc["A"][b]

    def best_plan_for_alpha(self, alpha):
        """Same structure as best_for_alpha, plus its query plans Q."""
        arc = self.archive()
        b, c, _, _ = self._best_index(arc, alpha)
        return c, arc["A"][b], arc["Q"][b]
