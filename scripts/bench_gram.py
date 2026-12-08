"""Micro-benchmark: ways to compute the column Gram matrices of Q on the GPU."""
import time

import torch

torch.backends.cuda.matmul.allow_tf32 = True


def timeit(fn, reps=20):
    fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / reps * 1e3


for n, E in [(16, 4096), (32, 2048)]:
    K = n * (n + 1) // 2
    Q = torch.randint(-1, 2, (E, K, n), dtype=torch.int8, device="cuda")

    def v_f32():
        Qf = Q.float(); Qa = Qf.abs()
        return Qf.transpose(1, 2) @ Qf, Qa.transpose(1, 2) @ Qa

    def v_f16():
        Qf = Q.half(); Qa = Qf.abs()
        return Qf.transpose(1, 2) @ Qf, Qa.transpose(1, 2) @ Qa

    def v_contig():
        Qf = Q.float(); Qa = Qf.abs()
        return Qf.transpose(1, 2).contiguous() @ Qf, Qa.transpose(1, 2).contiguous() @ Qa

    def v_einsum():
        Qf = Q.float(); Qa = Qf.abs()
        return torch.einsum("eki,ekj->eij", Qf, Qf), torch.einsum("eki,ekj->eij", Qa, Qa)

    def v_flat():
        # one big (E*n) x K by K x ... is not possible per env; use baddbmm-free trick: pos/neg split
        Qp = (Q == 1).float(); Qn = (Q == -1).float()
        X = torch.cat([Qp, Qn], 2)
        return X.transpose(1, 2) @ X

    def v_cast_only():
        Qf = Q.float(); Qa = Qf.abs()
        return Qf, Qa

    ref = v_f32()
    for name, fn in [("f32", v_f32), ("f16", v_f16), ("contig", v_contig), ("einsum", v_einsum),
                     ("posneg", v_flat), ("cast_only", v_cast_only)]:
        out = fn()
        ok = ""
        if name in ("f16", "contig", "einsum"):
            ok = "exact" if all(torch.equal(a.float(), b) for a, b in zip(out, ref)) else "MISMATCH"
        print(f"n {n} E {E} {name:10s} {timeit(fn):7.2f} ms {ok}", flush=True)
