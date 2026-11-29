"""Week-2 ladder statistics: Clopper-Pearson CIs per cell and same-seed
paired bootstrap differences for the pre-registered contrasts.
Usage: python scripts/diag_week2_analyze.py [isaac/results/diag_week2.json]"""
import json
import sys

import numpy as np
from scipy.stats import beta

P = sys.argv[1] if len(sys.argv) > 1 else "isaac/results/diag_week2.json"
D = json.load(open(P))

CONTRASTS = [("S1d", "S0d"), ("S1ed", "S1d"), ("S2d", "S1ed"), ("S2d", "S0d"), ("S2d", "Fd"),
             ("S0d", "S0f"), ("S1d", "S1f"), ("S1ed", "S1ef"), ("S2d", "S2f"),
             ("Ap", "S2d"), ("Ap", "Fd")]


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def paired(x, y, B=20000, seed=0):
    rng = np.random.default_rng(seed)
    d = x - y; n = len(d)
    bs = d[rng.integers(0, n, (B, n))].mean(axis=1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), int((d > 0).sum()), int((d < 0).sum())


print(f"{'cell':5s} {'succ':>6s} {'CP95':>16s} {'coll':>5s} {'tout':>5s} {'fallbk':>6s} {'escape':>6s} {'gated':>5s}  n")
for c, r in D.items():
    k = int(round(r["success"] * r["n"])); lo, hi = cp(k, r["n"])
    print(f"{c:5s} {r['success']:6.3f} [{lo:.3f}, {hi:.3f}] {r['collision']:5.2f} {r['timeout']:5.2f} "
          f"{r.get('fallback_rate', 0):6.3f} {r.get('escape_rate', 0):6.3f} {r.get('gated_frac', 0):5.2f} {r['n']}")

print("\npaired (same dev seeds) bootstrap differences, success:")
for a, b in CONTRASTS:
    if a not in D or b not in D:
        continue
    sa = {e["seed"]: e["success"] for e in D[a]["episodes"]}
    sb = {e["seed"]: e["success"] for e in D[b]["episodes"]}
    seeds = sorted(set(sa) & set(sb))
    x = np.array([sa[s] for s in seeds]); y = np.array([sb[s] for s in seeds])
    m, lo, hi, wins, losses = paired(x, y)
    print(f"  {a:4s} - {b:4s}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  wins {wins} losses {losses} ties {len(seeds)-wins-losses}")
