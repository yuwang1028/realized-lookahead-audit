"""Held-out foresight-value prediction (pre-registered 2026-10-21).

Can the physical variables PREDICT the MPC-minus-reactive gain on
configurations they were not fitted to, and is the product form better
than additive or single-variable forms? One row per configuration; no
new simulation. Groups for cross-validation are configuration families,
never episodes. Models M0-M5 and the acceptance rule are fixed in the
ledger before this script was run.

Usage: python scripts/heldout_prediction.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

R = os.path.join(os.path.dirname(__file__), "..", "results")
rows = []

# --- joint36: speed varies, hazard scale 1.0, interval 1
for r in json.load(open(os.path.join(R, "q1_commitment.json"))):
    v = r["speed_scale"]
    rows.append(dict(src="joint36", d=r["d_commit"], tau=0.1,
                     ev=max(0.0, 1.0 / v - 1.0), geom="mixed", gain=r["gain"]))
# --- twoaxis16: d_commit ladder x hazard ratio, interval 1
for r in json.load(open(os.path.join(R, "q1v2_two_axis.json"))):
    rows.append(dict(src="twoaxis16", d=r["d_commit"], tau=0.1,
                     ev=max(0.0, r["agent_scale"] - 1.0), geom="mixed", gain=r["gain"]))
# --- L1/L2/L3 replan ladders: fixed physics per layer, tau varies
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
                             ev=max(0.0, float(getattr(cfg, "agent_speed_scale", 1.0)) - 1.0),
                             geom="mixed", gain=g))
# --- layout12: 4 configurations x 3 geometry families, interval 1
for r in json.load(open(os.path.join(R, "layout_sensitivity.json"))):
    v = 1.0
    d = v * r["delay_steps"] * 0.1 + v * v / (2 * r["brake"])
    rows.append(dict(src="layout12", d=d, tau=0.1, ev=max(0.0, r["agent_scale"] - 1.0),
                     geom=r["layout"], gain=r["gain"]))

# --- Isaac operating points: external test only (from the ledger's Q1 table)
ISAAC = [  # name, v_robot, v_hazard, brake, replan interval
    ("OP1", 0.5, 0.4, 3.0, 1, +0.10), ("OP2", 1.8, 0.4, 0.8, 1, -0.10),
    ("OP3", 0.6, 1.2, 3.0, 1, +0.25), ("OP3b", 0.6, 0.9, 3.0, 1, +0.20),
    ("OP4", 1.8, 0.4, 0.8, 5, +0.80),
]
isaac = [dict(name=n, d=v * v / (2 * b), tau=i * 0.1, ev=max(0.0, h / v - 1.0),
              geom="corridor", gain=g) for n, v, h, b, i, g in ISAAC]

GEOMS = ["blind_corner", "warehouse", "corridor"]      # "mixed" = reference level


def design(rs, model):
    e = np.array([r["ev"] for r in rs]); d = np.array([r["d"] for r in rs]); t = np.array([r["tau"] for r in rs])
    one = np.ones(len(rs))
    if model == "M0": X = one[:, None]
    elif model == "M1": X = np.c_[one, e]
    elif model == "M2": X = np.c_[one, d]
    elif model == "M3": X = np.c_[one, e, d, t]
    elif model == "M4": X = np.c_[one, e, d, t, d * t]
    elif model == "M5":
        G = np.array([[1.0 if r["geom"] == g else 0.0 for g in GEOMS] for r in rs])
        X = np.c_[one, e, d, t, d * t, G]
    return X


def fit(Xtr, ytr):
    return np.linalg.lstsq(Xtr, ytr, rcond=None)[0]


MODELS = ["M0", "M1", "M2", "M3", "M4", "M5"]
LABEL = {"M0": "intercept only", "M1": "evasion only", "M2": "commitment only",
         "M3": "ev + d + tau (additive)", "M4": "+ d x tau (interaction)", "M5": "+ geometry"}
y = np.array([r["gain"] for r in rows])
groups = sorted({r["src"] for r in rows})
print(f"{len(rows)} configurations: " + ", ".join(f"{g}:{sum(r['src']==g for r in rows)}" for g in groups))
print(f"tau values: {sorted({r['tau'] for r in rows})}; d values: {len(sorted({round(r['d'],3) for r in rows}))} distinct")
print(f"tau>0.1 appears only in: {sorted({r['src'] for r in rows if r['tau']>0.1})}\n")


def metrics(pred, truth):
    sse = ((truth - pred) ** 2).sum(); sst = ((truth - truth.mean()) ** 2).sum()
    sign = np.mean(np.sign(pred) == np.sign(truth))
    return 1 - sse / sst, np.abs(truth - pred).mean(), sign


print("LEAVE-ONE-GROUP-OUT (groups = configuration families), pooled out-of-fold:")
print(f"  {'model':26s} {'R2':>7} {'MAE':>7} {'sign acc':>9}")
oof = {}
for m in MODELS:
    pred = np.zeros(len(rows))
    for g in groups:
        tr = [i for i, r in enumerate(rows) if r["src"] != g]
        te = [i for i, r in enumerate(rows) if r["src"] == g]
        b = fit(design([rows[i] for i in tr], m), y[tr])
        pred[te] = design([rows[i] for i in te], m) @ b
    oof[m] = pred
    r2, mae, sgn = metrics(pred, y)
    print(f"  {LABEL[m]:26s} {r2:7.3f} {mae:7.3f} {sgn:9.2f}")

print("\nLEAVE-ONE-CELL-OUT (secondary), pooled out-of-fold:")
print(f"  {'model':26s} {'R2':>7} {'MAE':>7} {'sign acc':>9}")
for m in MODELS:
    pred = np.zeros(len(rows))
    for i in range(len(rows)):
        tr = [j for j in range(len(rows)) if j != i]
        b = fit(design([rows[j] for j in tr], m), y[tr])
        pred[i] = design([rows[i]], m) @ b
    r2, mae, sgn = metrics(pred, y)
    print(f"  {LABEL[m]:26s} {r2:7.3f} {mae:7.3f} {sgn:9.2f}")

print("\nEXTERNAL TEST: fit on all 2D cells, predict the 5 Isaac operating points")
yi = np.array([r["gain"] for r in isaac])
for m in MODELS[:5]:
    b = fit(design(rows, m), y)
    p = design(isaac, m) @ b
    r2, mae, sgn = metrics(p, yi)
    print(f"  {LABEL[m]:26s} MAE {mae:5.3f} sign {sgn:4.2f} | " +
          " ".join(f"{isaac[k]['name']} {p[k]:+.2f}(obs {yi[k]:+.2f})" for k in range(len(isaac))))

print("\nPaired bootstrap on the grouped out-of-fold absolute errors (M4 - comparator):")
rng = np.random.default_rng(0)
for comp in ("M1", "M3"):
    d_err = np.abs(y - oof["M4"]) - np.abs(y - oof[comp])
    bs = d_err[rng.integers(0, len(d_err), (20000, len(d_err)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"  MAE(M4) - MAE({comp}) = {d_err.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"
          f"  ({'M4 better' if hi < 0 else 'M4 worse' if lo > 0 else 'no difference'})")
