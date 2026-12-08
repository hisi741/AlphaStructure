"""Batched AlphaStructure game on a torch device (thousands of games in parallel).

Same rules as core.py (coefficients restricted to {-1, 0, 1}).  With that
restriction everything the game needs comes out of four small Gram matrices:

    SA[i, j] = #columns where rows i and j of A are non-zero with the same sign
    OA[i, j] = #columns where they are non-zero with opposite signs
    SQ[i, j], OQ[i, j] = the same for columns i and j of Q

    action (i, j, +1)  [A_i += A_j,  Q_j -= Q_i]  is valid  iff SA = 0 and OQ = 0
    action (i, j, -1)  [A_i -= A_j,  Q_j += Q_i]  is valid  iff OA = 0 and SQ = 0

and for a valid action every overlapping entry cancels, so the change of the
number of non-zeros is known without applying it:

    d nnz(A) = nnz(A_j) - 2 * OA[i, j]   (k = +1)     nnz(A_j) - 2 * SA[i, j]   (k = -1)
    d nnz(Q) = nnz(Q_i) - 2 * SQ[i, j]   (k = +1)     nnz(Q_i) - 2 * OQ[i, j]   (k = -1)

This gives the action mask and the one-step cost change of all 2 m (m - 1)
actions with a few batched matrix products.
"""
import numpy as np
import torch

_BIG = 2 ** 30


class VecAlphaStructure:
    def __init__(self, B, num_envs, alpha_grid=(0.5,), max_steps=None, device="cpu",
                 allow_stop=True, seed=0, track_archive=True, objective="avg", worst_tb=0.05):
        """objective = "avg":   alpha * nnz(A) / N + (1 - alpha) * nnz(Q) / K   (section 4.1)
        objective = "worst": max(max_i nnz(A[:, i]), max_j nnz(Q[j, :]))       (section 4.3)
                             + worst_tb * (the "avg" cost), a small tie-breaker."""
        B = torch.as_tensor(np.asarray(B), dtype=torch.int8, device=device)
        self.B = B
        self.objective = objective
        self.worst_tb = worst_tb
        self.K, self.N = B.shape
        self.M = self.N
        self.E = num_envs
        self.device = torch.device(device)
        self.max_steps = max_steps or 4 * self.N
        self.allow_stop = allow_stop
        self.alpha_grid = torch.tensor(list(alpha_grid), dtype=torch.float32, device=device)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)
        m = self.M
        self.n_actions = 2 * m * m + 1
        self.stop_idx = 2 * m * m
        self.obs_int_dim = m * self.N + self.K * m
        self.obs_float_dim = 2
        self.A0 = torch.zeros((m, self.N), dtype=torch.int8, device=device)
        self.A0[:self.N] = torch.eye(self.N, dtype=torch.int8, device=device)
        self.Q0 = torch.zeros((self.K, m), dtype=torch.int8, device=device)
        self.Q0[:, :self.N] = B
        self._ar = torch.arange(num_envs, device=device)
        self._offdiag = ~torch.eye(m, dtype=torch.bool, device=device)

        self.A = self.A0.repeat(num_envs, 1, 1)
        self.Q = self.Q0.repeat(num_envs, 1, 1)
        self.t = torch.zeros(num_envs, dtype=torch.int32, device=device)
        self._sample_alpha()
        # results of the most recently finished episode of every env
        self.last_final_cost = torch.full((num_envs,), float("nan"), device=device)
        self.last_final_A = self.A.clone()
        self.last_len = torch.zeros(num_envs, dtype=torch.int32, device=device)

        # discovery archive: for every value of nnz(A), the smallest nnz(Q) seen so far
        self.track_archive = track_archive
        self.arch_size = m * self.N + 1
        self.arch_nnzq = torch.full((self.arch_size,), _BIG, dtype=torch.int64, device=device)
        self.arch_A = torch.zeros((self.arch_size, m, self.N), dtype=torch.int8, device=device)
        # best structure under the "worst" objective (one alpha per env object)
        self.wbest = (float("inf"), 0, 0, None)
        self.total_steps = 0
        self._refresh()
        self._update_archive(self.nnzA, self.nnzQ)
        self._track_worst(self.cost)

    # ------------------------------------------------------------------ state
    def _sample_alpha(self):
        self.alpha_idx = torch.randint(len(self.alpha_grid), (self.E,), device=self.device, generator=self.gen)
        self.alpha = self.alpha_grid[self.alpha_idx]
        self.last_alpha_idx = self.alpha_idx.clone()

    def set_alpha(self, alpha):
        """Fix alpha of all envs (use right after construction / reset_all)."""
        self.alpha_grid = torch.tensor([alpha], dtype=torch.float32, device=self.device)
        self._sample_alpha()
        self._refresh()

    def reset_all(self):
        self.A[:] = self.A0
        self.Q[:] = self.Q0
        self.t.zero_()
        self._sample_alpha()
        self._refresh()

    def _refresh(self):
        """Recompute Gram matrices, costs, action mask and one-step cost changes."""
        Af, Qf = self.A.float(), self.Q.float()
        Aa, Qa = Af.abs(), Qf.abs()
        PA = Af @ Af.transpose(1, 2)          # same-sign minus opposite-sign overlaps
        CA = Aa @ Aa.transpose(1, 2)          # same-sign plus opposite-sign overlaps
        SA, OA = (CA + PA) * 0.5, (CA - PA) * 0.5
        PQ = Qf.transpose(1, 2) @ Qf
        CQ = Qa.transpose(1, 2) @ Qa
        SQ, OQ = (CQ + PQ) * 0.5, (CQ - PQ) * 0.5
        row_nnz = Aa.sum(2)                   # (E, M) nnz of each row of A
        col_nnz = Qa.sum(1)                   # (E, M) nnz of each column of Q
        self.nnzA = row_nnz.sum(1)
        self.nnzQ = col_nnz.sum(1)
        self.cost = self._cost(self.nnzA, self.nnzQ)
        if self.objective == "worst":
            self.maxU = Aa.sum(1).max(1).values       # cells written by the worst update
            self.maxQ = Qa.sum(2).max(1).values       # cells read by the worst query
            self.cost = torch.maximum(self.maxU, self.maxQ) + self.worst_tb * self.cost

        od = self._offdiag
        E = self.E
        mm = self.M * self.M
        mask = torch.empty((E, self.n_actions), dtype=torch.bool, device=self.device)
        mask[:, :mm] = ((SA == 0) & (OQ == 0) & od).reshape(E, mm)
        mask[:, mm:2 * mm] = ((OA == 0) & (SQ == 0) & od).reshape(E, mm)
        mask[:, -1] = self.allow_stop
        self.mask = mask

        dA = torch.zeros((E, self.n_actions), device=self.device)
        dQ = torch.zeros((E, self.n_actions), device=self.device)
        dA[:, :mm] = (row_nnz[:, None, :] - 2 * OA).reshape(E, mm)
        dA[:, mm:2 * mm] = (row_nnz[:, None, :] - 2 * SA).reshape(E, mm)
        dQ[:, :mm] = (col_nnz[:, :, None] - 2 * SQ).reshape(E, mm)
        dQ[:, mm:2 * mm] = (col_nnz[:, :, None] - 2 * OQ).reshape(E, mm)
        self.dA, self.dQ = dA, dQ             # change of nnz(A), nnz(Q); meaningful where mask is True
        a = self.alpha[:, None]
        # one-step change of the "avg" cost (also used as the look-ahead feature for "worst")
        self.dcost = a * dA / self.N + (1 - a) * dQ / self.K

    def _cost(self, nnzA, nnzQ):
        return self.alpha * nnzA / self.N + (1 - self.alpha) * nnzQ / self.K

    def obs_int(self):
        return torch.cat([self.A.reshape(self.E, -1), self.Q.reshape(self.E, -1)], dim=1)

    def obs_float(self):
        return torch.stack([self.alpha, self.t.float() / self.max_steps], dim=1)

    # ------------------------------------------------------------------- step
    def apply(self, actions):
        """Apply row operations without episode bookkeeping (used by search baselines).
        STOP is ignored.  Refreshes the derived quantities."""
        self._apply_ops(actions)
        self.total_steps += self.E
        self._refresh()
        self._update_archive(self.nnzA, self.nnzQ)
        self._track_worst(self.cost)

    def _direct_cost(self):
        """Cost of the current states computed from A and Q (used for "worst")."""
        Aa, Qa = (self.A != 0).float(), (self.Q != 0).float()
        nA, nQ = Aa.sum((1, 2)), Qa.sum((1, 2))
        c = self._cost(nA, nQ)
        if self.objective == "worst":
            c = torch.maximum(Aa.sum(1).max(1).values, Qa.sum(2).max(1).values) + self.worst_tb * c
        return nA, nQ, c

    def _apply_ops(self, actions):
        m = self.M
        mm = m * m
        act = actions != self.stop_idx
        a = torch.where(act, actions, torch.zeros_like(actions))
        s = a // mm
        rem = a % mm
        i = rem // m
        j = rem % m
        k = ((1 - 2 * s) * act).to(torch.int8)          # 0 for STOP -> no change
        e = self._ar
        self.A[e, i] += k[:, None] * self.A[e, j]
        self.Q[e, :, j] -= k[:, None] * self.Q[e, :, i]
        return act

    def step(self, actions):
        """Returns (reward, done).  Finished envs are reset automatically; their
        final cost / matrix are kept in last_final_cost / last_final_A."""
        if self.objective == "avg":
            a2 = actions[:, None]
            nA = self.nnzA + self.dA.gather(1, a2).squeeze(1)
            nQ = self.nnzQ + self.dQ.gather(1, a2).squeeze(1)
            new_cost = self._cost(nA, nQ)
            act = self._apply_ops(actions)
        else:
            act = self._apply_ops(actions)
            nA, nQ, new_cost = self._direct_cost()
        reward = self.cost - new_cost
        self.t += 1
        self.total_steps += self.E
        self._update_archive(nA, nQ)
        self._track_worst(new_cost)
        done = (~act) | (self.t >= self.max_steps)
        d3 = done[:, None, None]
        self.last_final_cost = torch.where(done, new_cost, self.last_final_cost)
        self.last_final_A = torch.where(d3, self.A, self.last_final_A)
        self.last_len = torch.where(done, self.t, self.last_len)
        self.last_alpha_idx = self.alpha_idx.clone()     # alpha of the step just played
        self.A = torch.where(d3, self.A0, self.A)
        self.Q = torch.where(d3, self.Q0, self.Q)
        self.t = torch.where(done, torch.zeros_like(self.t), self.t)
        if len(self.alpha_grid) > 1:
            g = torch.randint(len(self.alpha_grid), (self.E,), device=self.device, generator=self.gen)
            self.alpha_idx = torch.where(done, g, self.alpha_idx)
            self.alpha = self.alpha_grid[self.alpha_idx]
        self._refresh()
        return reward, done

    # ---------------------------------------------------------------- archive
    def _update_archive(self, nnzA, nnzQ):
        """Keep, for every value of nnz(A), the smallest nnz(Q) seen and its matrix.
        Must be called while self.A still holds the states that nnzA / nnzQ describe."""
        if not self.track_archive:
            return
        val = nnzQ.long() * self.E + self._ar            # min -> smallest nnzQ, then an env index
        cur = torch.full((self.arch_size,), _BIG * self.E, dtype=torch.int64, device=self.device)
        cur.scatter_reduce_(0, nnzA.long(), val, reduce="amin")
        cur_q = cur // self.E
        improved = cur_q < self.arch_nnzq
        self.arch_nnzq = torch.where(improved, cur_q, self.arch_nnzq)
        self.arch_A = torch.where(improved[:, None, None], self.A[cur % self.E], self.arch_A)

    def _track_worst(self, cost):
        """Remember the best state under the "worst" objective.  Must be called
        while self.A still holds the states that `cost` describes."""
        if self.objective != "worst":
            return
        i = int(cost.argmin())
        c = float(cost[i])
        if c < self.wbest[0] - 1e-9:
            A = self.A[i]
            Aa = (A != 0)
            Qa = (self.Q[i] != 0)
            self.wbest = (c, int(Aa.sum(0).max()), int(Qa.sum(1).max()), A.cpu().numpy().copy())

    def merge_archive(self, other):
        """Merge the archive of another env (same problem) into this one."""
        better = other.arch_nnzq < self.arch_nnzq
        self.arch_nnzq[better] = other.arch_nnzq[better]
        self.arch_A[better] = other.arch_A[better]
        if other.wbest[0] < self.wbest[0]:
            self.wbest = other.wbest

    def archive(self):
        """Dict with the archive as NumPy arrays (only entries that were reached)."""
        seen = (self.arch_nnzq < _BIG).nonzero().flatten()
        return {
            "nnzA": seen.cpu().numpy(),
            "nnzQ": self.arch_nnzq[seen].cpu().numpy(),
            "A": self.arch_A[seen].cpu().numpy(),
            "N": self.N, "K": self.K,
        }

    def best_for_alpha(self, alpha):
        """(cost, cu, cq, A) of the best archived structure for a given alpha.
        For objective "worst": (cost, worst update, worst query, A) of the best state seen."""
        if self.objective == "worst":
            return float(self.wbest[0]), float(self.wbest[1]), float(self.wbest[2]), self.wbest[3]
        arc = self.archive()
        cu = arc["nnzA"] / self.N
        cq = arc["nnzQ"] / self.K            # (cu, cq) = average update / query cost
        c = alpha * cu + (1 - alpha) * cq
        b = int(np.argmin(c))
        return float(c[b]), float(cu[b]), float(cq[b]), arc["A"][b]
