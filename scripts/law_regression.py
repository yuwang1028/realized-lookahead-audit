"""Quantitative support for the law: gain ~ commitment x decision latency
+ evasion deficit. Fits an interaction regression on every 2D cell we
have (36-config joint sweep, 16-config two-axis sweep, L1-L3 budget
sweeps over replan interval), reports bootstrap CIs, standardized
effects and the interaction's incremental R^2, then predicts the five
Isaac operating points out of sample.

Definitions (stated for the paper):
  d_commit  = v * delay + v^2 / (2 a_brake)          [m]   commitment distance
  tau_dec   = replan_interval * 0.1 s                 [s]   decision latency
  evasion   = max(0, v_hazard / v_robot - 1)          [-]   hazard outruns robot
  gain      = success(MPC) - success(reactive)
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

R = os.path.join(os.path.dirname(__file__), "..", "results")
rows = []

# 36-config joint sweep (v varies, hazard scale 1.0, interval 1)
for r in json.load(open(os.path.join(R, "q1_commitment.json"))):
    v = r["speed_scale"]
    rows.append(dict(src="joint36", d=r["d_commit"], tau=0.1, ev=max(0.0, 1.0 / v - 1.0), gain=r["gain"]))
# 16-config two-axis sweep (v = 1.0, hazard scale varies, interval 1)
for r in json.load(open(os.path.join(R, "q1v2_two_axis.json"))):
    rows.append(dict(src="twoaxis16", d=r["d_commit"], tau=0.1, ev=max(0.0, r["agent_scale"] - 1.0), gain=r["gain"]))
# L1-L3 budget sweeps: fixed physics, replan interval varies
from drwm.envs.env import make_level_cfg
for L in ("L1", "L2", "L3"):
    cfg = make_level_cfg(L)
    v = float(getattr(cfg, "speed", 1.0)) * float(getattr(cfg, "speed_scale", 1.0))
    d = v * float(getattr(cfg, "actuation_delay", 0)) * 0.1 + v * v / (2 * float(cfg.brake))
    sw = json.load(open(os.path.join(R, f"{L}_sweep.json")))
    for k in sw["mpc"]:
        if k in sw["reactive"]:
            g = sw["mpc"][k]["success"]["mean"] - sw["reactive"][k]["success"]["mean"]
            rows.append(dict(src=f"{L}sweep", d=d, tau=int(k) * 0.1,
                             ev=max(0.0, float(getattr(cfg, "agent_speed_scale", 1.0)) - 1.0), gain=g))

X = np.array([[1, r["d"], r["tau"], r["d"] * r["tau"], r["ev"]] for r in rows])
y = np.array([r["gain"] for r in rows])
names = ["intercept", "d_commit", "tau_dec", "d_commit x tau_dec", "evasion"]


def ols(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    yh = X @ b
    r2 = 1 - ((y - yh) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return b, r2


b, r2 = ols(X, y)
b_noint, r2_noint = ols(X[:, [0, 1, 2, 4]], y)
rng = np.random.default_rng(0)
boots = []
for _ in range(5000):
    i = rng.integers(0, len(y), len(y))
    boots.append(ols(X[i], y[i])[0])
boots = np.array(boots)
sd = X[:, 1:].std(axis=0)
srcs = list(dict.fromkeys(r["src"] for r in rows))
counts = ", ".join("%s:%d" % (s, sum(r["src"] == s for r in rows)) for s in srcs)
print("cells: %d  (%s)" % (len(y), counts))
print(f"R^2 full = {r2:.3f}   R^2 without interaction = {r2_noint:.3f}   delta R^2 = {r2 - r2_noint:.3f}")
for j, n in enumerate(names):
    lo, hi = np.percentile(boots[:, j], [2.5, 97.5])
    std = f"  std.beta {b[j] * sd[j-1] / y.std():+.2f}" if j else ""
    print(f"  {n:20s} {b[j]:+.3f}  [{lo:+.3f}, {hi:+.3f}]{std}")

print("\nIsaac operating points, out of sample (d_commit with delay=0):")
isaac = [("OP1 low-low", 0.5, 3.0, 1, 0.4, 0.10), ("OP2 commitment@10Hz", 1.8, 0.8, 1, 0.4, -0.10),
         ("OP3 evasion 2.0x", 0.6, 3.0, 1, 1.2, 0.25), ("OP3b evasion 1.5x", 0.6, 3.0, 1, 0.9, 0.20),
         ("OP4 commitment@2Hz", 1.8, 0.8, 5, 0.4, 0.80)]
for name, v, br, it, vh, obs in isaac:
    d = v * v / (2 * br); tau = it * 0.1; ev = max(0.0, vh / v - 1.0)
    pred = b @ np.array([1, d, tau, d * tau, ev])
    print(f"  {name:22s} d={d:.2f} tau={tau:.1f} ev={ev:.2f}  predicted {pred:+.2f}  observed {obs:+.2f}")
json.dump({"n": len(y), "r2": r2, "r2_no_interaction": r2_noint, "coef": dict(zip(names, b.tolist())),
           "ci": {n: np.percentile(boots[:, j], [2.5, 97.5]).tolist() for j, n in enumerate(names)}},
          open(os.path.join(R, "law_regression.json"), "w"), indent=2)
