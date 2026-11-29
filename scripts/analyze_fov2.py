"""Q2 observability analysis of the pre-registered FOV rerun
(results/isaac_q1_op3_fov2_<fov>_<cond>.json from isaac/run_fov2.sh).
Per angle and controller: success with Clopper-Pearson CI, paired
MPC-minus-reactive gain, pre-commitment detection rate of the critical
hazard, first-detection distance, stratum shares and success per stratum,
decide latency. Usage: python scripts/analyze_fov2.py [results_dir]"""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import beta

R = sys.argv[1] if len(sys.argv) > 1 else "results"
rng = np.random.default_rng(0)


def cp(k, n, a=0.05):
    if n == 0:
        return (np.nan, np.nan)
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def paired(x, y, B=20000):
    d = np.array(x) - np.array(y)
    if len(d) == 0:
        return (np.nan,) * 3
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


files = sorted(glob.glob(os.path.join(R, "isaac_q1_op3_fov2_*.json")))
cells = {}
for p in files:
    d = json.load(open(p)); tag = os.path.basename(p).replace("isaac_q1_op3_fov2_", "").replace(".json", "")
    fov, cond = tag.split("_", 1); cells[(int(fov), cond)] = d

print(f"{'fov':>4} {'cond':8} {'ctrl':8} {'succ [CP95]':>22} {'coll':>5} {'tout':>5} {'preCommitDet':>12} {'firstDet m':>10} "
      f"{'visible/prev/never':>20} {'succ by stratum':>24} {'ms':>6}")
for (fov, cond), d in sorted(cells.items()):
    for ctrl in ("reactive", "mpc"):
        r = d[ctrl]
        if r.get("skipped"):
            continue
        k = int(round(r["success"] * r["n"])); lo, hi = cp(k, r["n"])
        line = f"{fov:>4} {cond:8} {ctrl:8} {r['success']:.3f} [{lo:.2f},{hi:.2f}]{'':>6} {r['collision']:5.2f} {r['timeout']:5.2f}"
        V = r.get("visibility", [])
        if V:
            pcd = np.mean([v["pre_commit_detected"] for v in V])
            fd = [v["first_detect_dist"] for v in V if v["first_detect_dist"] is not None]
            strata = {s: [v for v in V if v["stratum"] == s] for s in ("visible", "previously_seen", "never_seen")}
            shares = "/".join(f"{len(strata[s])/len(V):.2f}" for s in strata)
            sbs = "/".join(f"{np.mean([v['success'] for v in strata[s]]):.2f}" if strata[s] else "  -- " for s in strata)
            line += f" {pcd:12.2f} {np.mean(fd) if fd else float('nan'):10.2f} {shares:>20} {sbs:>24}"
        line += f" {r.get('decide_ms_mean', float('nan')):6.2f}"
        print(line)

print("\npaired MPC - reactive gain (same seeds):")
for (fov, cond), d in sorted(cells.items()):
    if d["reactive"].get("skipped"):
        continue
    g, lo, hi = paired(d["mpc"]["episodes"], d["reactive"]["episodes"])
    print(f"  {fov:>4} {cond:8}: {g:+.3f} [{lo:+.3f}, {hi:+.3f}]")

print("\nMPC: aware / govonly / rotonly minus plain (same seeds):")
for fov in sorted(set(f for f, _ in cells)):
    if (fov, "plain") not in cells:
        continue
    base = cells[(fov, "plain")]["mpc"]["episodes"]
    for cond in ("aware", "govonly", "rotonly"):
        if (fov, cond) in cells:
            g, lo, hi = paired(cells[(fov, cond)]["mpc"]["episodes"], base)
            print(f"  {fov:>4} {cond:8}: {g:+.3f} [{lo:+.3f}, {hi:+.3f}]  decide {cells[(fov, cond)]['mpc'].get('decide_ms_mean', float('nan')):.2f} ms "
                  f"vs plain {cells[(fov, 'plain')]['mpc'].get('decide_ms_mean', float('nan')):.2f} ms")

print("\nMPC plain, adjacent angles (same seeds):")
prev = None
for fov in sorted(set(f for f, c in cells if c == "plain")):
    cur = cells[(fov, "plain")]["mpc"]["episodes"]
    if prev:
        g, lo, hi = paired(cur, prev[1]); print(f"  {prev[0]}->{fov}: {g:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    prev = (fov, cur)
