"""Evaluate the Isaac-trained WM ensemble at the pre-registered operating
points, alongside the instruments' recorded numbers.

Pre-registered prediction (written before any run): in the niche OPs
(OP3b evasion, OP4 commitment x staleness) the learned ensemble lands
BETWEEN reactive and oracle-physics MPC; at OP1 (low-low) all three are
comparable. Landing mid-gap suffices: it shows the law prices learned
foresight, not just analytic foresight.

Usage: python eval_wm_isaac.py --op 4 --ckpt-dir /home/ubuntu/iwm_op4 --episodes 60
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np

from ops import OPS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, required=True)
    ap.add_argument("--ckpt-dir", type=str, required=True)
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--lam", type=float, default=4.0)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--lam-unc", type=float, default=0.5)
    ap.add_argument("--hazard", type=float, default=-1.0,
                    help="override op.hazard_speed (dose-response)")
    ap.add_argument("--interv-gain", type=float, default=0.0)
    ap.add_argument("--seed-base", type=int, default=1_000_000)
    args = ap.parse_args()
    op = OPS[args.op]
    if args.hazard >= 0:
        op.hazard_speed = args.hazard

    from bridge import IsaacNavEnv
    from drwm.controller import WMController, ControllerConfig
    from drwm.train import load_checkpoint
    from drwm.state import ObstacleTracker, build_state
    from drwm.metrics import bootstrap_ci

    members = [load_checkpoint(p) for p in
               sorted(glob.glob(os.path.join(args.ckpt_dir, "iwm_state_s*.pt")))]
    print(f"{op.name}: ensemble of {len(members)} Isaac-trained members", flush=True)
    ctrl = WMController(members, ControllerConfig(horizon=25, lambda_risk=args.lam, lambda_unc=args.lam_unc, incumbency=0.08, intervene_gain=args.interv_gain))

    env = IsaacNavEnv(op, seed=0)
    rows = []
    for ep in range(args.episodes):
        obs = env.reset(seed=args.seed_base + ep)
        tracker = ObstacleTracker(dt=0.1)
        tracker.update(obs["detections"])
        done, step, action = False, 0, 4
        while not done:
            if step % op.replan_interval == 0:
                state = build_state(obs, tracker)
                action = ctrl.act(state)
            obs, _r, done, info = env.step(action)
            tracker.update(obs["detections"])
            step += 1
        rows.append(float(info["success"]))
        if (ep + 1) % 10 == 0:
            print(f"  {ep+1}/{args.episodes} running {np.mean(rows):.2f}", flush=True)

    arr = np.array(rows)
    lo, hi = bootstrap_ci(arr)
    out = {"op": op.name, "wm_ens": float(arr.mean()), "ci": [lo, hi],
           "n": len(arr), "members": len(members)}
    os.makedirs("results", exist_ok=True)
    with open(f"results/isaac_wm_op{args.op}{args.tag}.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"WM DONE {op.name}: {out['wm_ens']:.2f} [{lo:.2f},{hi:.2f}]", flush=True)


if __name__ == "__main__":
    main()
