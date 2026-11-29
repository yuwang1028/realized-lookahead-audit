"""In-Isaac data collection with the 2D recipe: reactive policy + held
random exploration (+ optional WM policy for the DAgger round). Saves the
same npz schema as drwm.data.collect, so training runs unchanged on any
machine.

Usage (inside Isaac python, via xvfb-run):
    python collect_isaac.py --op 4 --episodes 400 --out /home/ubuntu/iop4_base.npz
    python collect_isaac.py --op 4 --episodes 150 --policy ckpt_dir --epsilon 0.2 \
        --out /home/ubuntu/iop4_dagger.npz
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np

from ops import OPS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, required=True)
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--random-ep-frac", type=float, default=0.10)
    ap.add_argument("--policy", type=str, default="",
                    help="dir with iwm_state ckpts -> WM-ensemble policy (DAgger)")
    ap.add_argument("--mpc", action="store_true",
                    help="use nominal MPC as behavior policy (success-signal data)")
    ap.add_argument("--ram2", action="store_true",
                    help="mover-class hazard demos: small random heading, "
                         "then held forward through mover traffic")
    ap.add_argument("--ram", action="store_true",
                    help="scripted hazard demos: random heading, then held "
                         "forward until collision (the controller's exact "
                         "counterfactual query, demonstrated)")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    op = OPS[args.op]

    from bridge import IsaacNavEnv
    from drwm.baselines import ReactiveController
    from drwm.state import ObstacleTracker, build_state
    from drwm.envs.env import N_ACTIONS, REOBSERVE

    env = IsaacNavEnv(op, seed=args.seed)
    if args.mpc:
        from drwm.controller import MPCController
        policy = MPCController(horizon=25, brake=float(op.brake_limit), accel=1.0,
                               robot_radius=0.30, speed_scale=op.speed_cap)
        needs_obs = False
        print("MPC behavior policy (success-signal collection)", flush=True)
    elif args.policy:
        from drwm.controller import WMController, ControllerConfig
        from drwm.train import load_checkpoint
        members = [load_checkpoint(p) for p in sorted(
            __import__("glob").glob(os.path.join(args.policy, "iwm_state_s*.pt")))]
        policy = WMController(members, ControllerConfig(horizon=25, incumbency=0.08))
        needs_obs = False
        print(f"DAgger collection with {len(members)}-member ensemble", flush=True)
    else:
        policy = ReactiveController(brake=float(op.brake_limit), robot_radius=0.45)
        needs_obs = True

    rng = np.random.default_rng(args.seed)
    vecs, grids, acts, colls, gds, gds_pre, eps_ = [], [], [], [], [], [], []
    stats = {"success": 0, "collision": 0, "timeout": 0}

    for ep in range(args.episodes):
        obs = env.reset(seed=args.seed * 100_000 + ep)
        tracker = ObstacleTracker(dt=0.1)
        tracker.update(obs["detections"])
        pure_random = rng.random() < args.random_ep_frac
        held, hold_left = 0, 0
        ram_spin = int(rng.integers(0, 26)) if args.ram else (
            int(rng.integers(0, 6)) if args.ram2 else 0)
        ram_dir = int(rng.integers(5, 7)) if args.ram else 5
        done = False
        prev_gd = None
        while not done:
            state = build_state(obs, tracker)
            if args.ram or args.ram2:
                a = ram_dir if ram_spin > 0 else 0
                ram_spin -= 1
            elif hold_left > 0:
                a = held
                hold_left -= 1
            elif pure_random or rng.random() < args.epsilon:
                held = int(rng.integers(N_ACTIONS - 1))  # no reobserve in Q1 OPs
                hold_left = int(rng.integers(3, 11))
                a = held
            else:
                a = policy.act(state, obs) if needs_obs else policy.act(state)
            d_pre = env._goal_dist()
            obs, _r, done, info = env.step(a)
            tracker.update(obs["detections"])
            vecs.append(state["vec"]); grids.append(state["grid"])
            acts.append(a); colls.append(float(info["collision"]))
            gds_pre.append(d_pre); gds.append(info["goal_dist"]); eps_.append(ep)
        for k in stats:
            stats[k] += int(info[k])
        if (ep + 1) % 25 == 0:
            print(f"  {ep+1}/{args.episodes} {stats} steps={len(vecs)}", flush=True)

    np.savez_compressed(args.out,
        vec=np.asarray(vecs, dtype=np.float32),
        grid=np.asarray(grids, dtype=np.float32),
        action=np.asarray(acts, dtype=np.int64),
        collision=np.asarray(colls, dtype=np.float32),
        goal_dist=np.asarray(gds, dtype=np.float32),
        goal_dist_pre=np.asarray(gds_pre, dtype=np.float32),
        episode=np.asarray(eps_, dtype=np.int64))
    print(f"saved {args.out}: {len(vecs):,} steps  {stats}", flush=True)


if __name__ == "__main__":
    main()
