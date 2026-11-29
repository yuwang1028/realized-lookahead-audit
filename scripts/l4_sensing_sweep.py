"""L4 — when feedback itself is unavailable: the sensing-cost sweep.

Occluded movers cannot be feedback-corrected; the only defenses are
prediction and BUYING observation. Sweep the sensing cost (reobserve time
substeps) and compare policies for spending it. Claim: adaptive
uncertainty-driven sensing dominates fixed schedules in the MIDDLE-cost
regime — when sensing is near-free everyone looks often, when it is
exorbitant nobody can afford it.

Cost note: c=0 (zero-time sensing) would break time semantics (free
reobserve loops, unreachable timeout); c=1 substep is the near-free floor.

Controllers:
  mpc_stale       MPC, never reobserves (feedback-only baseline)
  mpc_fixed       MPC + periodic reobserve (every 10 decisions)
  mpc_uncthr      MPC + uncertainty-threshold reobserve (non-learned adaptive)
  reactive_fixed  Reactive + periodic reobserve
  wm_adaptive     state-WM: learned uncertainty + reobserve inside V(s,a)
  oracle          MPC + privileged sensing (upper bound)

Usage: python scripts/l4_sensing_sweep.py --episodes 100
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from drwm.baselines import (FixedReobserveController, OracleSensingController,
                            ReactiveController, UncertaintyThresholdController)
from drwm.controller import ControllerConfig, MPCController, WMController
from drwm.envs.env import make_level_cfg
from drwm.eval import print_summary, run_episodes
from drwm.exp_tracker import log_result
from drwm.train import load_checkpoint

COSTS = [1, 2, 3, 5, 10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--ckpt", type=str, default="ckpt/L4_wm_state_s0.pt")
    ap.add_argument("--out", type=str, default="results/l4_sensing.json")
    args = ap.parse_args()
    model = load_checkpoint(args.ckpt)

    results = {}
    for c in COSTS:
        cfg = make_level_cfg("L4", reobserve_substeps=c)
        # Controller-side reobserve cost scales with the true time cost.
        ccfg = ControllerConfig(horizon=15, reobserve_cost=0.10 * c)
        ctrls = {
            "mpc_stale": (MPCController(horizon=15), False),
            "mpc_fixed": (FixedReobserveController(MPCController(horizon=15), period=10), True),
            "mpc_uncthr": (UncertaintyThresholdController(MPCController(horizon=15)), True),
            "reactive_fixed": (FixedReobserveController(ReactiveController(), period=10), True),
            "wm_adaptive": (WMController(model, ccfg), False),
            "oracle": (OracleSensingController(MPCController(horizon=15)), True),
        }
        print(f"=== sensing cost c={c} substeps ===", flush=True)
        for name, (ctrl, needs_obs) in ctrls.items():
            s = run_episodes(ctrl, n_episodes=args.episodes, replan_interval=1,
                             env_cfg=cfg, needs_obs=needs_obs)
            results.setdefault(name, {})[c] = s
            log_result(f"L4-sense-c{c}", name, s)
            print_summary(f"{name}@c{c}", s)

    os.makedirs("results", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    plot(results, args.out.replace(".json", ".png"))


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for name, per_c in results.items():
        cs = sorted(per_c)
        style = dict(marker="o", lw=2)
        if name == "oracle":
            style.update(ls="--", color="k", alpha=0.6)
        for ax, met in zip(axes, ("success", "collision", "reobserves")):
            ax.plot(cs, [per_c[c][met]["mean"] for c in cs], label=name, **style)
        lo = [per_c[c]["success"]["ci95"][0] for c in cs]
        hi = [per_c[c]["success"]["ci95"][1] for c in cs]
        axes[0].fill_between(cs, lo, hi, alpha=0.10)
    for ax, t in zip(axes, ("Task success", "Collision rate", "Reobserves / episode")):
        ax.set_xlabel("Sensing cost (reobserve substeps)")
        ax.set_title(t)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
