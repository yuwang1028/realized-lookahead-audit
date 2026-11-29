"""Hardware-in-the-loop K x f evaluation — runs ON the Jetson.

The controller (K-member ensemble) runs on the Jetson GPU and drives the 2D
L3 simulator (CPU). Unlike eval.run_episodes, the replan interval is NOT a
preset knob: each decision's wall-clock latency is measured in-loop and the
action is held for

    hold = max(1, ceil(latency_ms / budget_ms))

control steps, where budget_ms is the per-step compute allowance. With
budget_ms equal to the single-model latency, a K-member ensemble is forced
to replan every ~K steps — the C ~ K*f trade, but with the interval set by
measured hardware latency instead of assumed. Identical episode seeds across
cells (1_000_000 + ep), as in every closed-loop number in the paper.

Pre-registered (PAPER_EVIDENCE.md, HIL section) before running.

Usage (on Jetson, 15 W mode, clocks locked):
  LD_LIBRARY_PATH=$HOME/.local/lib PYTHONPATH=~/drwm/src python3 hil_eval.py \
      --members "ckpt/L3_wm_state_s*.pt" --K 1 2 3 --budget-ms 15 \
      --episodes 300 --out results/hil_b15.json
"""
import argparse
import glob
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch

from drwm.controller import ControllerConfig, WMController
from drwm.envs.env import DynamicNavEnv, make_level_cfg, REOBSERVE
from drwm.state import ObstacleTracker, build_state
from drwm.metrics import bootstrap_ci
from drwm.train import load_checkpoint


def run_cell(members, K, budget_ms, episodes, level, seed, dev):
    env_cfg = make_level_cfg(level)
    ctrl = WMController(members[:K], ControllerConfig(horizon=15, device=dev))
    env = DynamicNavEnv(env_cfg, seed=seed)
    # warm-up so CUDA init / clock ramp does not land on episode 0
    obs = env.reset(seed=seed)
    tr = ObstacleTracker(dt=env.cfg.dt); tr.update(obs["detections"])
    for _ in range(20):
        ctrl.act(build_state(obs, tr))
    if dev == "cuda":
        torch.cuda.synchronize()

    rows, lats, holds = [], [], []
    for ep in range(episodes):
        obs = env.reset(seed=seed + ep)
        tracker = ObstacleTracker(dt=env.cfg.dt)
        tracker.update(obs["detections"])
        done, step, action, hold_left = False, 0, 4, 0
        while not done:
            if hold_left == 0:
                state = build_state(obs, tracker)
                t0 = time.perf_counter()
                action = ctrl.act(state)
                if dev == "cuda":
                    torch.cuda.synchronize()
                lat = (time.perf_counter() - t0) * 1000.0
                hold = max(1, math.ceil(lat / budget_ms))
                lats.append(lat); holds.append(hold)
                hold_left = hold
            hold_left -= 1
            obs, _r, done, info = env.step(action)
            tracker.update(obs["detections"],
                           substeps=env.cfg.reobserve_substeps if action == REOBSERVE else 1)
            step += 1
        rows.append({"success": float(info["success"]),
                     "collision": float(info["collision"]),
                     "timeout": float(info["timeout"]), "time": info["time"]})
        if (ep + 1) % 20 == 0:
            print(f"  K={K} B={budget_ms}ms  {ep+1}/{episodes}  "
                  f"succ {np.mean([r['success'] for r in rows]):.3f}  "
                  f"lat p50 {np.percentile(lats,50):.1f}ms  "
                  f"hold mean {np.mean(holds):.2f}", flush=True)

    out = {"K": K, "budget_ms": budget_ms, "n": len(rows), "level": level}
    for key in ("success", "collision", "timeout", "time"):
        v = np.array([r[key] for r in rows]); lo, hi = bootstrap_ci(v)
        out[key] = {"mean": float(v.mean()), "ci95": [lo, hi]}
    out["latency_ms"] = {"p50": float(np.percentile(lats, 50)),
                         "p90": float(np.percentile(lats, 90)),
                         "mean": float(np.mean(lats))}
    out["hold_steps"] = {"mean": float(np.mean(holds)),
                         "hist": {int(h): int(c) for h, c in
                                  zip(*np.unique(holds, return_counts=True))}}
    out["effective_hz"] = 10.0 / float(np.mean(holds))
    out["episodes"] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", type=str, default="ckpt/L3_wm_state_s*.pt")
    ap.add_argument("--K", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--budget-ms", type=float, nargs="+", default=[15.0])
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--level", type=str, default="L3")
    ap.add_argument("--seed", type=int, default=1_000_000)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    paths = sorted(glob.glob(args.members))
    members = [load_checkpoint(p, device=dev) for p in paths]
    print(f"device={dev}  members={[os.path.basename(p) for p in paths]}", flush=True)

    cells = []
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for B in args.budget_ms:
        for K in args.K:
            c = run_cell(members, K, B, args.episodes, args.level, args.seed, dev)
            cells.append(c)
            print(f"CELL K={K} B={B}ms: success {c['success']['mean']:.3f} "
                  f"{[round(x,3) for x in c['success']['ci95']]} coll "
                  f"{c['collision']['mean']:.3f} lat p50 {c['latency_ms']['p50']:.1f}ms "
                  f"hold {c['hold_steps']['mean']:.2f} -> {c['effective_hz']:.1f} Hz",
                  flush=True)
            with open(args.out, "w") as f:   # checkpoint after every cell
                json.dump({"device": dev, "members": paths, "cells": cells}, f, indent=1)
    print(f"HIL DONE -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
