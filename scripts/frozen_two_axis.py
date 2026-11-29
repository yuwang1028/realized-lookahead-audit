"""MPC-frozen ablation on the Q1v2 two-axis grid: the MPC with its own
horizon (15) and two-phase candidates, hazards frozen. MPC - MPC-frozen
isolates anticipation of hazard motion exactly; MPC-frozen - DWA isolates
horizon/candidate structure. Same 16 configs, seeds and episode count.
Writes results/q1v2_two_axis_frozen.json.
"""
import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from drwm.controller import FrozenHazardMPC
from drwm.envs.env import EnvConfig
from drwm.eval import run_episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--out", type=str, default="results/q1v2_two_axis_frozen.json")
    args = ap.parse_args()
    base = {(r["brake"], r["delay_steps"], r["agent_scale"]): r
            for r in json.load(open("results/q1v2_two_axis_dwa.json"))}
    rows = []
    for (br, dl), asc in itertools.product([(2.4, 0), (1.2, 0), (1.2, 3), (0.6, 3)], [0.5, 1.0, 1.5, 2.0]):
        cfg = EnvConfig(accel=1.0, brake=br, actuation_delay=dl, agent_speed_scale=asc)
        s = run_episodes(FrozenHazardMPC(horizon=15, brake=br), n_episodes=args.episodes,
                         replan_interval=1, env_cfg=cfg)
        b = base[(br, dl, asc)]
        row = dict(b, frozen=s["success"]["mean"], frozen_ci=s["success"]["ci95"],
                   gain_mpc_frozen=round(b["mpc"] - s["success"]["mean"], 3),
                   gain_frozen_dwa=round(s["success"]["mean"] - b["dwa"], 3))
        rows.append(row)
        print(f"d_commit={b['d_commit']:.2f} agents×{asc}  rea={b['reactive']:.2f} dwa={b['dwa']:.2f} "
              f"frozen={row['frozen']:.2f} mpc={b['mpc']:.2f}  MPC-frozen={row['gain_mpc_frozen']:+.2f} "
              f"frozen-DWA={row['gain_frozen_dwa']:+.2f}", flush=True)
        json.dump(rows, open(args.out, "w"), indent=2)
    print("FROZEN DONE", flush=True)


if __name__ == "__main__":
    main()
