"""Environment-sensitivity check for the foresight gain: does its direction
hold per layout? Runs reactive vs MPC on each named layout at four
representative two-axis cells (low-low, high-commitment, high-evasion,
both), 100 episodes each, identical seeds. Writes results/layout_sensitivity.json.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from drwm.baselines import ReactiveController
from drwm.controller import MPCController
from drwm.envs.env import EnvConfig
from drwm.eval import run_episodes

CELLS = [("low-low", 2.4, 0, 0.5), ("high-commitment", 0.6, 3, 0.5),
         ("high-evasion", 2.4, 0, 2.0), ("both", 0.6, 3, 2.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layouts", nargs="+", default=["corridor", "lshape", "warehouse"])
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--out", type=str, default="results/layout_sensitivity.json")
    args = ap.parse_args()
    rows = []
    for lay in args.layouts:
        for name, br, dl, asc in CELLS:
            cfg = EnvConfig(layout=lay, accel=1.0, brake=br, actuation_delay=dl, agent_speed_scale=asc)
            s_m = run_episodes(MPCController(horizon=15, brake=br), n_episodes=args.episodes,
                               replan_interval=1, env_cfg=cfg)
            s_r = run_episodes(ReactiveController(brake=br, react_time=0.15 + dl * 0.1),
                               n_episodes=args.episodes, replan_interval=1, env_cfg=cfg, needs_obs=True)
            row = dict(layout=lay, cell=name, brake=br, delay_steps=dl, agent_scale=asc,
                       mpc=s_m["success"]["mean"], mpc_ci=s_m["success"]["ci95"],
                       reactive=s_r["success"]["mean"], rea_ci=s_r["success"]["ci95"],
                       gain=round(s_m["success"]["mean"] - s_r["success"]["mean"], 3))
            rows.append(row)
            print(f"{lay:10s} {name:16s} reactive={row['reactive']:.2f} mpc={row['mpc']:.2f} gain={row['gain']:+.2f}", flush=True)
            json.dump(rows, open(args.out, "w"), indent=2)
    print("LAYOUT DONE", flush=True)


if __name__ == "__main__":
    main()
