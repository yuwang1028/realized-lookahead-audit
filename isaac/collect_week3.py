"""Week-3 Step 2a — learner-visited states for risk-head calibration
(pre-registered in PAPER_EVIDENCE).

Behaviour policy: the existing ensemble (ckpt/iwm_op3b_bc) through the
S1-analog selector (hard gate on predicted risk, min-risk fallback, tau
escape) with held epsilon-random exploration, exactly as collect_isaac.py
did for the DAgger rounds. Seeds 3e6+ep: COLLECTION seeds, disjoint from
the dev gate seeds (2e6+ep) and the frozen test seeds (1e6+ep). Saves the
standard npz schema; candidate ramp labels are attached afterwards by
scripts/label_ramp.py (no Isaac needed).
Usage: xvfb-run -a ~/isaac-venv/bin/python collect_week3.py --op 3 --episodes 120 --out results/w3_states.npz
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np

from ops import OPS
from diag_week2 import RepairedWMController

SEED0 = 3_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=120)
    ap.add_argument("--epsilon", type=float, default=0.15)
    ap.add_argument("--ckpt-dir", type=str, default="../ckpt/iwm_op3b_bc")
    ap.add_argument("--out", type=str, default="results/w3_states.npz")
    ap.add_argument("--mpc", action="store_true", help="MPC-driven behaviour (success-rich states)")
    ap.add_argument("--seed0", type=int, default=SEED0)
    ap.add_argument("--stride", type=int, default=1, help="save every k-th state")
    args = ap.parse_args()
    op = OPS[args.op]
    from bridge import IsaacNavEnv
    from drwm.state import ObstacleTracker, build_state

    env = IsaacNavEnv(op, seed=0)
    if args.mpc:
        from drwm.controller import MPCController
        policy = MPCController(horizon=25, brake=float(op.brake_limit), accel=1.0,
                               robot_radius=0.30, speed_scale=op.speed_cap)
        policy.reset = lambda: setattr(policy, "_last_action", None)
    else:
        from drwm.train import load_checkpoint
        members = [load_checkpoint(p, device="cuda") for p in
                   sorted(glob.glob(os.path.join(args.ckpt_dir, "iwm_state_s*.pt")))]
        policy = RepairedWMController(members, selector="S1")
    rng = np.random.default_rng(args.seed0)
    vecs, grids, acts, colls, gds, gds_pre, eps_ = [], [], [], [], [], [], []
    stats = {"success": 0, "collision": 0, "timeout": 0}
    for ep in range(args.episodes):
        obs = env.reset(seed=args.seed0 + ep)
        policy.reset()
        tracker = ObstacleTracker(dt=0.1); tracker.update(obs["detections"])
        held, hold_left, done, step, a = 0, 0, False, 0, 4
        while not done:
            state = build_state(obs, tracker)
            if hold_left > 0:
                a = held; hold_left -= 1
            elif rng.random() < args.epsilon:
                held = int(rng.integers(7)); hold_left = int(rng.integers(3, 11)); a = held
            elif step % op.replan_interval == 0:
                a = policy.act(state)
            d_pre = env._goal_dist()
            obs, _r, done, info = env.step(a); tracker.update(obs["detections"]); step += 1
            if (step - 1) % args.stride == 0 or done:
                vecs.append(state["vec"]); grids.append(state["grid"]); acts.append(a)
                colls.append(float(info["collision"])); gds_pre.append(d_pre); gds.append(info["goal_dist"]); eps_.append(ep)
        for k in stats:
            stats[k] += int(info[k])
        if (ep + 1) % 10 == 0:
            print(f"  {ep+1}/{args.episodes} {stats} steps={len(vecs)}", flush=True)
            np.savez_compressed(args.out, vec=np.asarray(vecs, np.float32), grid=np.asarray(grids, np.float32),
                                action=np.asarray(acts, np.int64), collision=np.asarray(colls, np.float32),
                                goal_dist=np.asarray(gds, np.float32), goal_dist_pre=np.asarray(gds_pre, np.float32),
                                episode=np.asarray(eps_, np.int64))
    np.savez_compressed(args.out, vec=np.asarray(vecs, np.float32), grid=np.asarray(grids, np.float32),
                        action=np.asarray(acts, np.int64), collision=np.asarray(colls, np.float32),
                        goal_dist=np.asarray(gds, np.float32), goal_dist_pre=np.asarray(gds_pre, np.float32),
                        episode=np.asarray(eps_, np.int64))
    print(f"saved {args.out}: {len(vecs):,} steps {stats}", flush=True)
    print("COLLECT DONE", flush=True)


if __name__ == "__main__":
    main()
