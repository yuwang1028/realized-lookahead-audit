"""Q3 — Given one extra unit of compute, think more reliably or think again
sooner?

Fixed compute C ~ K * f: compare (ensemble size K, replan frequency f) at
constant product on the L3 (mismatch) environment with the state variant.
Members are trained on the SAME aggregate with different seeds — pure
initialization diversity, no data confound.

Hypothesized crossover: variance-dominated regime -> buy diversity (K);
staleness-dominated regime -> buy freshness (f).

Usage:
  python scripts/q3_alloc_sweep.py --train      # train missing members
  python scripts/q3_alloc_sweep.py --eval       # run the K x f grid
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from drwm.controller import ControllerConfig, WMController
from drwm.data import load
from drwm.envs.env import make_level_cfg
from drwm.eval import print_summary, run_episodes
from drwm.exp_tracker import log_result
from drwm.train import load_checkpoint, save_checkpoint, train_wm

N_MEMBERS = 10
DATA = "data/L3_train_d2.npz"
MEMBER = "ckpt/q3_state_m{i}.pt"
# (K, replan_interval): C ~ K * (10 / interval) held near 10 units
GRID = [(1, 1), (2, 2), (3, 3), (5, 5), (10, 10)]


def train_members(args):
    data = load(DATA)
    for i in range(N_MEMBERS):
        path = MEMBER.format(i=i)
        if os.path.exists(path):
            print(f"skip {path}")
            continue
        m, h = train_wm("state", data, epochs=20, horizon=15, seed=100 + i,
                        pos_weight_override=50.0, verbose=False)
        save_checkpoint(m, path, extra={"history": h})
        print(f"trained member {i}: risk={h[-1]['risk']:.3f}", flush=True)


def eval_grid(args):
    cfg_env = make_level_cfg("L3")
    ccfg = ControllerConfig(horizon=15)
    members = [load_checkpoint(MEMBER.format(i=i)) for i in range(N_MEMBERS)]
    results = []
    for K, interval in GRID:
        ctrl = WMController(members[:K], ccfg)
        s = run_episodes(ctrl, n_episodes=args.episodes, replan_interval=interval,
                         env_cfg=cfg_env)
        row = {"K": K, "interval": interval, "hz": 10 / interval,
               "success": s["success"]["mean"], "ci": s["success"]["ci95"],
               "collision": s["collision"]["mean"],
               "decide_ms": s["decide_ms_per_step"]["mean"]}
        results.append(row)
        log_result("q3-alloc", f"K{K}_f{10//interval}Hz", s, replan_interval=interval)
        print_summary(f"K={K} @{10/interval:.1f}Hz", s)

    os.makedirs("results", exist_ok=True)
    with open("results/q3_alloc.json", "w") as f:
        json.dump(results, f, indent=2)
    plot(results)


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    xs = [f"K={r['K']}\n{r['hz']:.1f}Hz" for r in results]
    ys = [r["success"] for r in results]
    lo = [r["ci"][0] for r in results]
    hi = [r["ci"][1] for r in results]
    ax.errorbar(range(len(xs)), ys,
                yerr=[[y - a for y, a in zip(ys, lo)], [b - y for y, b in zip(ys, hi)]],
                marker="o", capsize=4, lw=2)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(xs, fontsize=8)
    ax.set_xlabel("Allocation (diversity K  <->  freshness f), C ~ K·f fixed")
    ax.set_ylabel("Task success (L3)")
    ax.set_title("Q3: think more reliably vs think again sooner")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("results/q3_alloc.png", dpi=140)
    print("saved results/q3_alloc.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--episodes", type=int, default=100)
    args = ap.parse_args()
    if args.train:
        train_members(args)
    if args.eval:
        eval_grid(args)
