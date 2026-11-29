"""Q2 — How much foresight is enough?  H*_pred ≈ H_commit.

For one physics config, build ONE dataset (base + one DAgger round via an
H=15 model), then train models that differ ONLY in label/rollout horizon
H in {5,8,10,12,15,20,25} and measure closed-loop success. Claim: success
jumps when H crosses the physical commitment horizon
    t_commit = tau + v/brake  (steps: /dt)
and the jump location MOVES when braking gets weaker.

  brake=1.2: t_commit ~ 0.93s  -> H* ~ 12-15 predicted
  brake=0.6: t_commit ~ 1.77s  -> H* ~ 20+  predicted

Usage: python scripts/q2_horizon_scan.py --brake 1.2
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from drwm.controller import ControllerConfig, WMController
from drwm.data import collect, merge
from drwm.envs.env import EnvConfig
from drwm.eval import print_summary, run_episodes
from drwm.exp_tracker import log_result
from drwm.train import save_checkpoint, train_wm

HS = [5, 8, 10, 12, 15, 20, 25]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brake", type=float, default=1.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hs", type=int, nargs="+", default=HS)
    args = ap.parse_args()
    cfg = EnvConfig(accel=1.0, brake=args.brake)
    tag = f"q2-b{args.brake}"
    t_commit = 0.0 + 1.0 / args.brake
    print(f"=== {tag}: t_commit ~ {t_commit:.2f}s -> H_commit ~ {t_commit/0.1:.0f} steps ===",
          flush=True)

    base = collect(800, seed=args.seed, epsilon=0.05, random_ep_frac=0.10,
                   env_cfg=cfg, verbose=False)
    m15, _ = train_wm("state", base, epochs=20, horizon=15, seed=args.seed,
                      pos_weight_override=50.0, verbose=False)
    onp = collect(150, seed=args.seed + 5000, epsilon=0.20, random_ep_frac=0.0,
                  env_cfg=cfg, policy=WMController(m15, ControllerConfig(horizon=15)),
                  verbose=False)
    agg = merge([base, onp])
    print(f"dataset fixed: {len(agg['vec']):,} steps", flush=True)

    for H in args.hs:
        m, h = train_wm("state", agg, epochs=20, horizon=H, seed=args.seed,
                        pos_weight_override=50.0, verbose=False)
        save_checkpoint(m, f"ckpt/{tag}_s{args.seed}_H{H}.pt", extra={"history": h})
        s = run_episodes(WMController(m, ControllerConfig(horizon=H)),
                         n_episodes=100, replan_interval=1, env_cfg=cfg)
        log_result(f"{tag}-s{args.seed}", f"H{H}", s, replan_interval=1)
        print_summary(f"{tag} H={H}", s)


if __name__ == "__main__":
    main()
