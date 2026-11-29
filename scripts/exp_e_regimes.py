"""Experiment E — compute allocation across physical regimes (pre-registered
2026-10-21). Existing data-diverse L3 members (L3_wm_state_s0/s1/s2); K x f
grids at C~10 {(1,1),(2,2),(3,3)} and C~5 {(1,2),(2,4),(3,6)}; regimes: L3
default, high-commitment (brake 0.6, actuation_delay 3), high-evasion
(agent_speed_scale 1.5). n=200, seeds 1e6+ep, per-episode rows saved.
Usage: python scripts/exp_e_regimes.py --episodes 200
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from drwm.controller import ControllerConfig, WMController
from drwm.envs.env import make_level_cfg
from drwm.eval import run_episodes
from drwm.train import load_checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--out", type=str, default="results/exp_e_regimes.json")
args = ap.parse_args()
members = [load_checkpoint(f"ckpt/L3_wm_state_s{i}.pt") for i in range(3)]
REGIMES = {"L3": {}, "high_commitment": {"brake": 0.6, "actuation_delay": 3}, "high_evasion": {"agent_speed_scale": 1.5}}
GRIDS = {"C10": [(1, 1), (2, 2), (3, 3)], "C5": [(1, 2), (2, 4), (3, 6)]}
out = json.load(open(args.out)) if os.path.exists(args.out) else {}
rng = np.random.default_rng(0)
for reg, ov in REGIMES.items():
    cfg = make_level_cfg("L3", **ov)
    for budget, grid in GRIDS.items():
        for K, itv in grid:
            name = f"{reg}/{budget}/K{K}@{10/itv:.1f}Hz"
            if name in out:
                continue
            s = run_episodes(WMController(members[:K], ControllerConfig(horizon=15)), n_episodes=args.episodes,
                             replan_interval=itv, env_cfg=cfg)
            out[name] = {"success": s["success"]["mean"], "ci": s["success"]["ci95"], "collision": s["collision"]["mean"],
                         "timeout": s["timeout"]["mean"], "decide_ms": s["decide_ms_per_step"]["mean"],
                         "episodes": [e["success"] for e in s["episodes"]]}
            print(f"{name:34s} succ {out[name]['success']:.3f} {out[name]['ci']} coll {out[name]['collision']:.2f}", flush=True)
            json.dump(out, open(args.out, "w"), indent=1)
print("\npaired vs K=1 within each regime/budget:")
for reg in REGIMES:
    for budget, grid in GRIDS.items():
        base = out[f"{reg}/{budget}/K1@{10/grid[0][1]:.1f}Hz"]["episodes"]
        for K, itv in grid[1:]:
            e = out[f"{reg}/{budget}/K{K}@{10/itv:.1f}Hz"]["episodes"]
            d = np.array(e) - np.array(base); bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            print(f"  {reg:16s} {budget}: K{K} − K1 {d.mean():+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]")
print("EXP E DONE", flush=True)
