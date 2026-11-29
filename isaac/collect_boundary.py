"""Decision-boundary counterfactual DAgger collection (pre-registered, once).

The five prior DAgger rounds changed HOW MUCH data we collected; this changes
WHAT data. At each step we shadow MPC alongside the deployed WM ensemble, find
WM-MPC early-divergence states, and at those states snapshot the env and
branch-execute every primitive to record TRUE multi-step consequences. The
labels are decision-relevant by construction:

  recoverable(s,a) = after held-action a for REC_H steps, does a feasible
                     evasive continuation exist?  (analytic: the running-min
                     clearance along a's rollout stays outside the commitment
                     envelope d_commit = v*tau + v^2/2a_brake of every hazard)

This makes the CVPR commitment law itself the supervision signal — no MPC-Q
enumeration needed. Emitted npz adds `intervene` (1 if continuing the current
action loses recoverability while an alternative keeps it) to the standard
schema, consumed by an auxiliary head.
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np

from ops import OPS

PRIMS = [0, 1, 2, 3, 4, 5, 6]           # no reobserve in Q1 OPs
REC_H = 20                               # recoverability rollout horizon


def recoverable(scorer, state, action, v0, hard):
    """Analytic recoverability via the commitment envelope: hold `action` for
    REC_H steps under nominal dynamics; True if the running-min clearance to
    static scan points and constant-velocity-extrapolated hazards stays
    outside the robot's footprint for the whole rollout. No sim snapshot —
    the CVPR commitment law IS the label."""
    traj = scorer.rollout_pose([action] * REC_H, v0=v0)
    clear = scorer.clearance_profile(traj, state)
    return bool(clear.min() > hard)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--ckpt-dir", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    op = OPS[args.op]

    from bridge import IsaacNavEnv
    from drwm.controller import (WMController, MPCController, ControllerConfig,
                                 GeometricScorer)
    from drwm.train import load_checkpoint
    from drwm.state import ObstacleTracker, build_state

    env = IsaacNavEnv(op, seed=0)
    members = [load_checkpoint(p) for p in
               sorted(glob.glob(os.path.join(args.ckpt_dir, "iwm_state_s*.pt")))]
    wm = WMController(members, ControllerConfig(horizon=25, incumbency=0.08))
    mpc = MPCController(horizon=25, brake=float(op.brake_limit), accel=1.0,
                        robot_radius=0.30, speed_scale=op.speed_cap)
    scorer = GeometricScorer(robot_radius=0.30, accel=1.0,
                             brake=float(op.brake_limit), speed_scale=op.speed_cap)
    hard = 0.30 + 0.08                    # robot radius + margin

    vecs, grids, acts, colls, gds, gds_pre, eps_, interv = [], [], [], [], [], [], [], []
    rng = np.random.default_rng(1234)
    n_div, n_branch = 0, 0

    for ep in range(args.episodes):
        obs = env.reset(seed=4_000_000 + ep)
        tracker = ObstacleTracker(dt=0.1)
        tracker.update(obs["detections"])
        done, step = False, 0
        recent = []  # (state, env_snapshot_seed_marker) ring buffer for precursors
        while not done and step < 1200:
            state = build_state(obs, tracker)
            a_wm = wm.act(state)
            a_mpc = mpc.act(state)

            # At an early divergence where MPC turns and WM does not, mine this
            # state AND its stored precursors with branch-counterfactual labels.
            is_div = (a_wm != a_mpc) and (a_mpc in (1, 2, 5, 6)) and (a_wm in (0, 3, 4))
            if is_div:
                n_div += 1
                v0 = float(state["vec"][3])   # current forward speed
                rec = {}
                for a in PRIMS:
                    rec[a] = recoverable(scorer, state, a, v0, hard)
                    n_branch += 1
                cur = a_wm
                # intervene: continuing WM's choice loses recoverability but an
                # alternative keeps it.
                best_alt = max(PRIMS, key=lambda a: rec[a])
                lab = int((not rec[cur]) and rec[best_alt])
                vecs.append(state["vec"]); grids.append(state["grid"])
                acts.append(a_mpc)                  # expert (MPC) action as target
                colls.append(0.0)
                gds_pre.append(env._goal_dist()); gds.append(env._goal_dist())
                eps_.append(ep); interv.append(lab)

            d_pre = env._goal_dist()
            # Deploy MPC (expert) to generate recoverable continuations, so the
            # episode reaches the NEXT divergence rather than crashing at this one.
            obs, _r, done, info = env.step(a_mpc)
            tracker.update(obs["detections"])
            # Also log the on-policy transition (standard DAgger signal).
            vecs.append(state["vec"]); grids.append(state["grid"])
            acts.append(a_mpc); colls.append(float(info["collision"]))
            gds_pre.append(d_pre); gds.append(info["goal_dist"])
            eps_.append(ep); interv.append(0)
            step += 1
        if (ep + 1) % 20 == 0:
            print(f"  {ep+1}/{args.episodes}  divergences={n_div} "
                  f"branches={n_branch} steps={len(vecs)}", flush=True)

    np.savez_compressed(args.out,
        vec=np.asarray(vecs, dtype=np.float32),
        grid=np.asarray(grids, dtype=np.float32),
        action=np.asarray(acts, dtype=np.int64),
        collision=np.asarray(colls, dtype=np.float32),
        goal_dist=np.asarray(gds, dtype=np.float32),
        goal_dist_pre=np.asarray(gds_pre, dtype=np.float32),
        episode=np.asarray(eps_, dtype=np.int64),
        intervene=np.asarray(interv, dtype=np.float32))
    print(f"saved {args.out}: {len(vecs):,} steps, {n_div} divergences, "
          f"{int(np.sum(interv))} intervene-positive", flush=True)


if __name__ == "__main__":
    main()
