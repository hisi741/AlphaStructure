"""Compare finished PPO runs with the best known cost per alpha.

Example:  python scripts/summarize.py runs/abl1/* --ref runs/base_quick/range_sum_n16_s0.json
"""
import argparse
import json
import os

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--ref", required=True)
p.add_argument("--ref_method", default="sa_best")
args = p.parse_args()
ref = {a: v["cost"] for a, v in json.load(open(args.ref))["search"][args.ref_method].items()}
print(f"{'run':28s} {'time':>6s} | gap to reference in % (mean over alpha): greedy / best sample / best seen | per-alpha greedy gap %")
for run in args.runs:
    f = os.path.join(run, "result.json")
    if not os.path.exists(f):
        continue
    r = json.load(open(f))
    al = list(r["eval"])
    g = [100 * (r["eval"][a]["greedy_cost"] / ref[a] - 1) for a in al]
    s = [100 * (r["eval"][a]["sample_best"] / ref[a] - 1) for a in al]
    b = [100 * (r["archive_best"][a] / ref[a] - 1) for a in al]
    m = lambda x: sum(x) / len(x)  # noqa: E731
    print(f"{os.path.basename(run):28s} {r['train_time']:6.0f} | {m(g):6.2f} / {m(s):6.2f} / {m(b):6.2f} | "
          + " ".join(f"{a}:{x:.1f}" for a, x in zip(al, g)))
