"""Commitment x decision-latency factorial (follow-up, pre-registered
2026-10-21 in PAPER_EVIDENCE). 4 commitment levels (brake x actuation
delay at fixed robot speed) x 4 replan intervals, hazard speed fixed;
MPC, VFH hold-aware, VFH hold-blind and VO at every cell on identical
seeds. Saves per-episode outcomes so the difference-in-differences can
be bootstrapped at the seed level. Usage:
  python scripts/factorial_dtau.py --episodes 200 [--out results/factorial_dtau.json]
"""
import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from drwm.baselines import ReactiveController
from drwm.controller import MPCController, VOController
from drwm.envs.env import EnvConfig
from drwm.eval import run_episodes

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--out", type=str, default="results/factorial_dtau.json")
ap.add_argument("--commit-idx", type=int, default=-1, help="run only this commitment level (0-3) for parallel shards")
args = ap.parse_args()

COMMIT = [(2.4, 0), (1.2, 0), (1.2, 3), (0.6, 3)]      # (brake, actuation delay steps) -> d = 0.21/0.42/0.72/1.13
INTERVALS = [1, 2, 5, 10]                                # replan interval steps -> tau = 0.1/0.2/0.5/1.0 s
if args.commit_idx >= 0:
    COMMIT = [COMMIT[args.commit_idx]]
out = json.load(open(args.out)) if os.path.exists(args.out) else {}
for (br, dl), itv in itertools.product(COMMIT, INTERVALS):
    v = 1.0
    d = v * dl * 0.1 + v * v / (2 * br)
    key = f"d{d:.2f}_tau{itv*0.1:.1f}"
    if key in out:
        print(f"skip {key}"); continue
    cfg = EnvConfig(accel=1.0, brake=br, actuation_delay=dl, agent_speed_scale=1.0)
    ctrls = {
        "mpc": (MPCController(horizon=15, brake=br), False),
        "vfh_hold": (ReactiveController(brake=br, react_time=0.15 + itv * 0.1), True),
        "vfh_blind": (ReactiveController(brake=br, react_time=0.15), True),
        "vo": (VOController(brake=br), False),
    }
    cell = {"brake": br, "delay_steps": dl, "d_commit": round(d, 3), "interval": itv, "tau": itv * 0.1}
    for name, (c, needs_obs) in ctrls.items():
        s = run_episodes(c, n_episodes=args.episodes, replan_interval=itv, env_cfg=cfg, needs_obs=needs_obs)
        cell[name] = {"success": s["success"]["mean"], "collision": s["collision"]["mean"],
                      "timeout": s["timeout"]["mean"], "decide_ms": s["decide_ms_per_step"]["mean"],
                      "episodes": [e["success"] for e in s["episodes"]]}
    out[key] = cell
    g = {b: cell["mpc"]["success"] - cell[b]["success"] for b in ("vfh_hold", "vfh_blind", "vo")}
    print(f"{key}: mpc {cell['mpc']['success']:.2f} hold {cell['vfh_hold']['success']:.2f} blind {cell['vfh_blind']['success']:.2f} "
          f"vo {cell['vo']['success']:.2f} | gain vs hold {g['vfh_hold']:+.2f} blind {g['vfh_blind']:+.2f} vo {g['vo']:+.2f}", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
print("FACTORIAL DONE", flush=True)
