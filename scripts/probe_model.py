"""Counterfactual probe suite — the model-quality dashboard that in-sample
AUC cannot provide. The controller's queries are counterfactual held
sequences; these probes ask exactly those questions on synthesized states:

  A. wall ahead at distance d, moving fast  -> risk(forward) should rise as
     d shrinks below ~1.3m (10 steps at 1 m/s + robot radius); risk(stop)
     should stay low.
  B. cart closing head-on at distance d     -> risk(stop) should rise as
     d shrinks below ~1.5m; risk(evasive turn) should stay lower.

Usage: python scripts/probe_model.py --ckpt ckpt/wm_dr_s0.pt
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from drwm.state import GRID_SIZE, GRID_EXTENT, VEC_DIM, GRID_DIM, TRACK_DIM
from drwm.train import load_checkpoint


def base_vec(goal_dist=10.0, v=1.0):
    vec = np.zeros(VEC_DIM, dtype=np.float32)
    vec[0] = goal_dist / 10.0
    vec[1], vec[2] = 0.0, 1.0  # goal dead ahead
    vec[3] = v
    vec[5] = 0.95  # battery
    vec[6] = 0.8   # time remaining
    return vec


def grid_with_wall(dist):
    """Wall segment perpendicular to heading at distance `dist`."""
    g = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    half, cell = GRID_EXTENT / 2, GRID_EXTENT / GRID_SIZE
    ix = int((dist + half) / cell)
    if 0 <= ix < GRID_SIZE:
        for y in np.arange(-1.6, 1.6, cell / 2):
            iy = int((y + half) / cell)
            g[iy, ix] = 1.0
    return g.reshape(-1)


@torch.no_grad()
def risk_of(model, vec, grid, action, horizon=10):
    h0 = model.encode(torch.tensor(vec).unsqueeze(0), torch.tensor(grid).unsqueeze(0))
    out = model.rollout(h0, torch.full((1, horizon), action, dtype=torch.long))
    return float(torch.sigmoid(out["risk"])[0].max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="ckpt/wm_dr_s0.pt")
    args = ap.parse_args()
    m = load_checkpoint(args.ckpt)

    print("A. wall ahead (moving at 1 m/s):   d     risk(fwd)  risk(stop)")
    for d in (2.5, 2.0, 1.5, 1.2, 1.0, 0.8, 0.6):
        vec = base_vec(v=1.0)
        grid = grid_with_wall(d)
        print(f"                                {d:5.1f}   {risk_of(m, vec, grid, 0):8.3f}"
              f"   {risk_of(m, vec, grid, 4):8.3f}")

    for radius, label in ((0.4, "cart"), (0.3, "pedestrian")):
        print(f"B. {label} (r={radius}) closing head-on, robot stopped:"
              "  d   risk(stop)  risk(turn_L)")
        for d in (3.0, 2.5, 2.0, 1.5, 1.2, 0.9):
            vec = base_vec(v=0.0)
            vec[8: 8 + TRACK_DIM] = [d, 0.0, -1.0, 0.0, radius, 0.1]
            grid = np.zeros(GRID_DIM, dtype=np.float32)
            print(f"                                {d:5.1f}   {risk_of(m, vec, grid, 4):8.3f}"
                  f"   {risk_of(m, vec, grid, 1):8.3f}")


if __name__ == "__main__":
    main()
