"""Experiment C (2D) — velocity-obstacle instrument on the 16-cell two-axis
grid, same cells and seeds as q1v2_two_axis.py, with the reactive and MPC
instruments rerun in the same process so every contrast is paired.
Per-episode outcomes are saved. Usage: python scripts/vo_two_axis.py --episodes 100
"""
import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from drwm.baselines import ReactiveController
from drwm.controller import MPCController, VOController, DWAController
from drwm.envs.env import EnvConfig
from drwm.eval import run_episodes

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=100)
ap.add_argument("--out", type=str, default="results/vo_two_axis.json")
args = ap.parse_args()

brakes_delays = [(2.4, 0), (1.2, 0), (1.2, 3), (0.6, 3)]
agent_scales = [0.5, 1.0, 1.5, 2.0]
rng = np.random.default_rng(0)


def paired(a, b, B=10000):
    d = np.array(a) - np.array(b); bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


rows = []
for (br, dl), asc in itertools.product(brakes_delays, agent_scales):
    v = 1.0
    d_commit = v * dl * 0.1 + v * v / (2 * br)
    cfg = EnvConfig(accel=1.0, brake=br, actuation_delay=dl, agent_speed_scale=asc)
    ctrls = {
        "reactive": (ReactiveController(brake=br, react_time=0.15 + dl * 0.1), True),
        "dwa": (DWAController(brake=br), False),
        "vo": (VOController(brake=br), False),
        "mpc": (MPCController(horizon=15, brake=br), False),
    }
    res = {}
    for name, (c, needs_obs) in ctrls.items():
        s = run_episodes(c, n_episodes=args.episodes, replan_interval=1, env_cfg=cfg, needs_obs=needs_obs)
        res[name] = {"success": s["success"]["mean"], "collision": s["collision"]["mean"],
                     "timeout": s["timeout"]["mean"], "decide_ms": s["decide_ms_per_step"]["mean"],
                     "episodes": [e["success"] for e in s["episodes"]]}
    row = {"brake": br, "delay_steps": dl, "agent_scale": asc, "d_commit": round(d_commit, 3), **res}
    for a, b in (("vo", "reactive"), ("mpc", "reactive"), ("mpc", "vo"), ("dwa", "reactive"), ("vo", "dwa")):
        row[f"{a}_minus_{b}"] = paired(res[a]["episodes"], res[b]["episodes"])
    rows.append(row)
    print(f"d_commit={d_commit:.2f} agents×{asc}  rea={res['reactive']['success']:.2f} dwa={res['dwa']['success']:.2f} "
          f"vo={res['vo']['success']:.2f} mpc={res['mpc']['success']:.2f} | vo−rea {row['vo_minus_reactive'][0]:+.2f} "
          f"mpc−rea {row['mpc_minus_reactive'][0]:+.2f} mpc−vo {row['mpc_minus_vo'][0]:+.2f}", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(rows, open(args.out, "w"), indent=1)
print("VO SWEEP DONE", flush=True)
