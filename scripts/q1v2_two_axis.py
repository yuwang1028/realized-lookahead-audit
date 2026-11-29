"""Q1v2 — two-axis foresight-gain characterization.

Q1v1's single-variable collapse failed for an informative reason: foresight
gain has two independent sources. Slow robots can't EVADE (hazard speed >
maneuvering authority: reactive collides 0.45+ even with near-zero stopping
distance); fast robots can't STOP (commitment distance). Q1v2 sweeps the two
axes independently at fixed robot speed and fixed time budget:

  x1: d_commit = v*tau + v^2/(2*brake)   via brake x delay
  x2: hazard/robot speed ratio            via agent_speed_scale

Claim to test: gain(x1, x2) rises along both axes; reactive control is
sufficient only in the low-low corner.

Usage: python scripts/q1v2_two_axis.py --episodes 100
"""
import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from drwm.baselines import ReactiveController
from drwm.controller import MPCController
from drwm.envs.env import EnvConfig
from drwm.eval import run_episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--out", type=str, default="results/q1v2_two_axis.json")
    args = ap.parse_args()

    brakes_delays = [(2.4, 0), (1.2, 0), (1.2, 3), (0.6, 3)]  # d_commit ladder
    agent_scales = [0.5, 1.0, 1.5, 2.0]

    rows = []
    for (br, dl), asc in itertools.product(brakes_delays, agent_scales):
        v = 1.0
        d_commit = v * dl * 0.1 + v * v / (2 * br)
        cfg = EnvConfig(accel=1.0, brake=br, actuation_delay=dl,
                        agent_speed_scale=asc)
        mpc = MPCController(horizon=15, brake=br)
        rea = ReactiveController(brake=br, react_time=0.15 + dl * 0.1)
        s_m = run_episodes(mpc, n_episodes=args.episodes, replan_interval=1,
                           env_cfg=cfg)
        s_r = run_episodes(rea, n_episodes=args.episodes, replan_interval=1,
                           env_cfg=cfg, needs_obs=True)
        row = {
            "brake": br, "delay_steps": dl, "agent_scale": asc,
            "d_commit": round(d_commit, 3),
            "mpc": s_m["success"]["mean"], "mpc_coll": s_m["collision"]["mean"],
            "reactive": s_r["success"]["mean"], "rea_coll": s_r["collision"]["mean"],
            "gain": round(s_m["success"]["mean"] - s_r["success"]["mean"], 3),
        }
        rows.append(row)
        print(f"d_commit={d_commit:.2f} agents×{asc}  mpc={row['mpc']:.2f} "
              f"reactive={row['reactive']:.2f} gain={row['gain']:+.2f}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
    plot(rows, args.out.replace(".json", ".png"))


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    import matplotlib.pyplot as plt

    dcs = sorted({r["d_commit"] for r in rows})
    ascs = sorted({r["agent_scale"] for r in rows})
    M = np.full((len(ascs), len(dcs)), np.nan)
    for r in rows:
        M[ascs.index(r["agent_scale"]), dcs.index(r["d_commit"])] = r["gain"]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.imshow(M, origin="lower", cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(dcs)))
    ax.set_xticklabels([f"{d:.2f}" for d in dcs])
    ax.set_yticks(range(len(ascs)))
    ax.set_yticklabels([f"×{a}" for a in ascs])
    ax.set_xlabel("Commitment distance d_commit (m)")
    ax.set_ylabel("Hazard speed scale")
    for i in range(len(ascs)):
        for j in range(len(dcs)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i,j]:+.2f}", ha="center", va="center",
                        color="w", fontsize=10)
    fig.colorbar(im, label="Foresight gain (MPC − reactive)")
    ax.set_title("Q1v2: two axes of foresight value")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    import os as _os
    _base = _os.path.splitext(path)[0]
    fig.savefig(_base + ".pdf"); fig.savefig(_base + ".svg")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
