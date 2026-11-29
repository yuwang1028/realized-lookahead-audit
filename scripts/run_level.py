"""Full pipeline for one physics level (L0..L4): base collection -> train ->
2 counterfactual DAgger rounds -> budget sweep, with the level's EnvConfig
threaded through collection, DAgger, and evaluation alike.

Usage:
    python scripts/run_level.py --level L1
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from drwm.baselines import ReactiveController
from drwm.controller import MPCController, WMController
from drwm.data import collect, load, merge, save
from drwm.envs.env import make_level_cfg
from drwm.eval import print_summary, run_episodes
from drwm.exp_tracker import log_result
from drwm.models.wm import VARIANTS
from drwm.train import load_checkpoint, save_checkpoint, train_wm


def train_all(data, args, tag):
    for v in VARIANTS:
        m, h = train_wm(v, data, epochs=args.epochs, seed=args.seed,
                        horizon=args.horizon,
                        pos_weight_override=args.pos_weight, verbose=False)
        save_checkpoint(m, ckpt_path(args, v), extra={"history": h, "stage": tag})
        print(f"  [{tag}] trained {v}: " +
              "  ".join(f"{k}={val:.3f}" for k, val in h[-1].items()), flush=True)


def ckpt_path(args, variant):
    return os.path.join("ckpt", f"{args.level}_wm_{variant}_s{args.seed}.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=str, default="L1")
    ap.add_argument("--episodes", type=int, default=800)
    ap.add_argument("--dagger-episodes", type=int, default=150)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pos-weight", type=float, default=50.0)
    ap.add_argument("--sweep-episodes", type=int, default=100)
    # Under inertia, forward-commit crashes from the critical 0.9-1.5m band
    # land at steps 9-12 — straddling an H=10 horizon boundary and producing
    # contradictory labels. H=15 puts them solidly inside the horizon, and
    # gives braking outcomes full visibility. Same horizon for the WM
    # controller AND MPC (fairness).
    ap.add_argument("--horizon", type=int, default=15)
    args = ap.parse_args()
    cfg = make_level_cfg(args.level)
    os.makedirs("data", exist_ok=True)
    os.makedirs("ckpt", exist_ok=True)

    print(f"=== [{args.level}] base collection ===", flush=True)
    base = collect(args.episodes, seed=args.seed, epsilon=0.05,
                   random_ep_frac=0.10, env_cfg=cfg, verbose=False)
    save(base, f"data/{args.level}_train_s{args.seed}.npz")
    print(f"  {len(base['vec']):,} steps", flush=True)

    print(f"=== [{args.level}] initial training ===", flush=True)
    train_all(base, args, "init")

    from drwm.controller import ControllerConfig
    ccfg = ControllerConfig(horizon=args.horizon)

    parts = [base]
    for rnd in (1, 2):
        print(f"=== [{args.level}] DAgger round {rnd} ===", flush=True)
        for i, v in enumerate(VARIANTS):
            ctrl = WMController(load_checkpoint(ckpt_path(args, v)), ccfg)
            d = collect(args.dagger_episodes,
                        seed=args.seed + 9000 * rnd + 1000 * i,
                        epsilon=0.20, random_ep_frac=0.0,
                        env_cfg=cfg, policy=ctrl, verbose=False)
            parts.append(d)
        agg = merge(parts)
        save(agg, f"data/{args.level}_train_s{args.seed}_d{rnd}.npz")
        print(f"  aggregate {len(agg['vec']):,} steps", flush=True)
        train_all(agg, args, f"dagger{rnd}")

    print(f"=== [{args.level}] budget sweep ===", flush=True)
    ctrls = {
        "reactive": (ReactiveController(), True),
        "mpc": (MPCController(horizon=args.horizon), False),
    }
    for v in VARIANTS:
        ctrls[f"wm_{v}"] = (
            WMController(load_checkpoint(ckpt_path(args, v)), ccfg), False)
    results = {}
    for k in (1, 2, 5, 10):
        for name, (c, needs_obs) in ctrls.items():
            s = run_episodes(c, n_episodes=args.sweep_episodes, replan_interval=k,
                             env_cfg=cfg, needs_obs=needs_obs)
            results.setdefault(name, {})[k] = s
            log_result(f"{args.level}-sweep", name, s, replan_interval=k)
            print_summary(f"{name}@{k}", s)

    with open(f"results/{args.level}_sweep.json", "w") as f:
        json.dump(results, f, indent=2)
    plot(results, f"results/{args.level}_success_vs_budget.png", args.level)
    print("=== done ===")


def plot(results, path, level):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, per_k in results.items():
        ks = sorted(per_k)
        hz = [10 / k for k in ks]
        for ax, met in zip(axes, ("success", "collision")):
            mean = [per_k[k][met]["mean"] for k in ks]
            lo = [per_k[k][met]["ci95"][0] for k in ks]
            hi = [per_k[k][met]["ci95"][1] for k in ks]
            ax.plot(hz, mean, marker="o", label=name)
            ax.fill_between(hz, lo, hi, alpha=0.12)
    for ax, t in zip(axes, ("Task success", "Collision rate")):
        ax.set_xlabel("Replan frequency (Hz)")
        ax.set_title(f"{level}: {t}")
        ax.set_xscale("log")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
