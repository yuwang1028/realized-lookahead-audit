"""The core experiment: Success vs. compute budget (replan interval sweep).

Runs every controller at replan intervals [1, 2, 5, 10] (10/5/2/1 Hz at
dt=0.1) on the same episode seeds, writes results JSON and the headline plot.

Usage:
    python scripts/sweep_budget.py --ckpt ckpt --episodes 100 --out results/
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from drwm.baselines import ReactiveController
from drwm.controller import MPCController, WMController
from drwm.eval import print_summary, run_episodes
from drwm.exp_tracker import log_result
from drwm.models.wm import VARIANTS
from drwm.train import load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="ckpt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--intervals", type=int, nargs="+", default=[1, 2, 5, 10])
    ap.add_argument("--out", type=str, default="results")
    ap.add_argument("--milestone", type=str, default="sweep",
                    help="label for the experiment tracker log")
    args = ap.parse_args()

    controllers = {
        "reactive": (ReactiveController(), True),
        "mpc": (MPCController(), False),
    }
    for v in VARIANTS:
        path = os.path.join(args.ckpt, f"wm_{v}_s{args.seed}.pt")
        if os.path.exists(path):
            controllers[f"wm_{v}"] = (WMController(load_checkpoint(path)), False)
        else:
            print(f"note: {path} missing, skipping wm_{v}")

    os.makedirs(args.out, exist_ok=True)
    results = {}
    for k in args.intervals:
        print(f"\n=== replan interval {k} ({10 / k:.0f} Hz) ===")
        for name, (ctrl, needs_obs) in controllers.items():
            s = run_episodes(ctrl, n_episodes=args.episodes, replan_interval=k,
                             needs_obs=needs_obs)
            results.setdefault(name, {})[k] = s
            log_result(args.milestone, name, s, replan_interval=k)
            print_summary(name, s)

    out_path = os.path.join(args.out, "budget_sweep.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved -> {out_path}")
    plot(results, os.path.join(args.out, "success_vs_budget.png"))


def plot(results: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, per_k in results.items():
        ks = sorted(per_k)
        hz = [10 / k for k in ks]
        for ax, metric in zip(axes, ("success", "collision")):
            mean = [per_k[k][metric]["mean"] for k in ks]
            lo = [per_k[k][metric]["ci95"][0] for k in ks]
            hi = [per_k[k][metric]["ci95"][1] for k in ks]
            ax.plot(hz, mean, marker="o", label=name)
            ax.fill_between(hz, lo, hi, alpha=0.15)
    for ax, metric in zip(axes, ("Task success", "Collision rate")):
        ax.set_xlabel("Replan frequency (Hz)")
        ax.set_ylabel(metric)
        ax.set_xscale("log")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
