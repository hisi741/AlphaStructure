"""Train a masked-PPO agent on the AlphaStructure game.

Example:  python scripts/train.py --n 8 --total_steps 2e7 --out runs/ppo/n8_s0
"""
import argparse
import os
import sys
from dataclasses import fields

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from alphastructure.ppo import Config, train  # noqa: E402

p = argparse.ArgumentParser()
for f in fields(Config):
    if f.type is bool:
        p.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
    elif f.name in ("alphas", "hidden"):
        cast = float if f.name == "alphas" else int
        p.add_argument(f"--{f.name}", type=lambda s, c=cast: tuple(c(x) for x in s.split(",")), default=f.default)
    elif f.type is int:
        p.add_argument(f"--{f.name}", type=lambda s: int(float(s)), default=f.default)
    else:
        p.add_argument(f"--{f.name}", type=f.type, default=f.default)
cfg = Config(**vars(p.parse_args()))
model, env, result = train(cfg)
print(f"trained {result['train_steps']:.3g} steps in {result['train_time']:.0f}s")
print("alpha  greedy  best-of-samples  best-seen-in-training")
for a, r in result["eval"].items():
    print(f"{a:>5}  {r['greedy_cost']:.4f}  {r['sample_best']:.4f}  {result['archive_best'][a]:.4f}")
