"""DWA-style strong reactive baseline on the Q1v2 two-axis grid (same 16
configs, seeds and episode count as q1v2_two_axis.json). Writes
results/q1v2_two_axis_dwa.json with the DWA success per cell next to the
stored reactive / MPC numbers, so the foresight gain can be re-read as
MPC - DWA (anticipation only) and DWA - reactive (dynamics evaluation).
"""
import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from drwm.controller import DWAController
from drwm.envs.env import EnvConfig
from drwm.eval import run_episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--out", type=str, default="results/q1v2_two_axis_dwa.json")
    args = ap.parse_args()
    base = {(r["brake"], r["delay_steps"], r["agent_scale"]): r
            for r in json.load(open("results/q1v2_two_axis.json"))}
    brakes_delays = [(2.4, 0), (1.2, 0), (1.2, 3), (0.6, 3)]
    agent_scales = [0.5, 1.0, 1.5, 2.0]
    rows = []
    for (br, dl), asc in itertools.product(brakes_delays, agent_scales):
        cfg = EnvConfig(accel=1.0, brake=br, actuation_delay=dl, agent_speed_scale=asc)
        dwa = DWAController(horizon=10, brake=br)
        s = run_episodes(dwa, n_episodes=args.episodes, replan_interval=1, env_cfg=cfg)
        b = base[(br, dl, asc)]
        row = dict(b, dwa=s["success"]["mean"], dwa_ci=s["success"]["ci95"],
                   dwa_coll=s["collision"]["mean"],
                   gain_mpc_dwa=round(b["mpc"] - s["success"]["mean"], 3),
                   gain_dwa_rea=round(s["success"]["mean"] - b["reactive"], 3))
        rows.append(row)
        print(f"d_commit={b['d_commit']:.2f} agents×{asc}  reactive={b['reactive']:.2f} "
              f"dwa={row['dwa']:.2f} mpc={b['mpc']:.2f}  MPC-DWA={row['gain_mpc_dwa']:+.2f} "
              f"DWA-REA={row['gain_dwa_rea']:+.2f}", flush=True)
        json.dump(rows, open(args.out, "w"), indent=2)
    print("DWA DONE", flush=True)


if __name__ == "__main__":
    main()
