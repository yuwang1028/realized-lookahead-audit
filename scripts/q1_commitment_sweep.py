"""Q1 — When is foresight worth computing?

Sweep the three physical knobs of commitment distance
    d_commit = v * tau + v^2 / (2 * a_brake)
(speed_scale, brake, actuation delay) and measure the foresight gain
    gain = success(MPC, nominal-aware) - success(reactive, brake-aware)
at full replan rate. Training-free: MPC is the clean foresight instrument,
reactive the no-foresight instrument; both are given the true physical
constants (no privileged information asymmetry beyond foresight itself).

The characterization claim to test: gain collapses onto a single curve as a
function of d_commit — different (v, a, tau) routes to the same commitment
distance buy the same value of foresight.

Usage: python scripts/q1_commitment_sweep.py --episodes 100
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
    ap.add_argument("--out", type=str, default="results/q1_commitment.json")
    args = ap.parse_args()

    speed_scales = [0.6, 1.0, 1.4, 1.8]
    brakes = [0.6, 1.2, 2.4]
    delays = [0, 1, 3]  # steps of 0.1 s

    rows = []
    for ss, br, dl in itertools.product(speed_scales, brakes, delays):
        v = 1.0 * ss  # top commanded speed
        tau = dl * 0.1
        d_commit = v * tau + v * v / (2 * br)
        cfg = EnvConfig(accel=1.0, brake=br, speed_scale=ss, actuation_delay=dl)

        mpc = MPCController(horizon=15, brake=br, speed_scale=ss)
        rea = ReactiveController(brake=br, react_time=0.15 + tau)

        s_m = run_episodes(mpc, n_episodes=args.episodes, replan_interval=1,
                           env_cfg=cfg)
        s_r = run_episodes(rea, n_episodes=args.episodes, replan_interval=1,
                           env_cfg=cfg, needs_obs=True)
        row = {
            "speed_scale": ss, "brake": br, "delay_steps": dl,
            "d_commit": round(d_commit, 3),
            "mpc": s_m["success"]["mean"], "mpc_coll": s_m["collision"]["mean"],
            "reactive": s_r["success"]["mean"], "rea_coll": s_r["collision"]["mean"],
            "gain": round(s_m["success"]["mean"] - s_r["success"]["mean"], 3),
        }
        rows.append(row)
        print(f"ss={ss} brake={br} delay={dl}  d_commit={d_commit:.2f}m  "
              f"mpc={row['mpc']:.2f} reactive={row['reactive']:.2f} "
              f"gain={row['gain']:+.2f}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
    plot(rows, args.out.replace(".json", ".png"))


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    markers = {0.6: "o", 1.0: "s", 1.4: "^", 1.8: "D"}
    colors = {0: "#2a9d8f", 1: "#e9c46a", 3: "#d62828"}
    for r in rows:
        axes[0].scatter(r["d_commit"], r["gain"],
                        marker=markers[r["speed_scale"]],
                        color=colors[r["delay_steps"]], s=55, alpha=0.85)
        axes[1].scatter(r["d_commit"], r["reactive"],
                        marker=markers[r["speed_scale"]],
                        color=colors[r["delay_steps"]], s=55, alpha=0.85)
    axes[0].set_ylabel("Foresight gain (MPC − reactive)")
    axes[1].set_ylabel("Reactive success")
    for ax in axes:
        ax.set_xlabel("Commitment distance  v·τ + v²/2a  (m)")
        ax.grid(alpha=0.3)
    from matplotlib.lines import Line2D
    handles = ([Line2D([], [], marker=m, ls="", color="k", label=f"v×{s}")
                for s, m in markers.items()] +
               [Line2D([], [], marker="o", ls="", color=c, label=f"delay {d*100}ms")
                for d, c in colors.items()])
    axes[0].legend(handles=handles, fontsize=7, ncol=2)
    fig.suptitle("Q1: value of foresight vs physical commitment distance")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
