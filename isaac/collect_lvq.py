"""Learner-visitation exact-action Q collection (minimal version of the
follow-up method). Three changes from collect_boundary.py, each targeting a
diagnosed failure:

  (1) LEARNER drives (a_t = a_WM), MPC is only a shadow -> data is sampled
      from d_{pi_WM}, the deployment distribution, not d_{pi_MPC}.
  (2) EXACT-ACTION counterfactuals: at consequential-disagreement states,
      branch every primitive and record true Q(s,a) = -lambda*collision +
      progress over H steps (analytic rollout), so the model learns
      left-vs-right, not just turn-vs-straight.
  (3) Consequential filter: keep states where Delta Q =
      Q(s,a_MPC) - Q(s,a_WM) > delta (the disagreement actually matters).

Emits an npz with per-action Q targets {q_actions, q_values} consumed by a
Q head, plus the standard transition schema (learner states, MPC labels).
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np

from ops import OPS

PRIMS = [0, 1, 2, 3, 4, 5, 6]
QH = 25                 # Q rollout horizon
LAMBDA_COL = 5.0        # collision penalty in Q
DELTA = 0.3             # consequential-disagreement threshold on Delta Q


def q_value(scorer, state, action, v0, goal_dir, goal_dist, hard):
    """Analytic Q: progress toward goal minus collision penalty, over QH
    steps of holding `action` under nominal dynamics."""
    traj = scorer.rollout_pose([action] * QH, v0=v0)
    clear = scorer.clearance_profile(traj, state)
    collided = clear.min() < hard
    prog = min(float(traj[-1] @ goal_dir), goal_dist)
    return prog - (LAMBDA_COL if collided else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=250)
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
    wm = WMController(members, ControllerConfig(horizon=25, incumbency=0.08,
                                                intervene_gain=3.0))
    mpc = MPCController(horizon=25, brake=float(op.brake_limit), accel=1.0,
                        robot_radius=0.30, speed_scale=op.speed_cap)
    scorer = GeometricScorer(robot_radius=0.30, accel=1.0,
                             brake=float(op.brake_limit), speed_scale=op.speed_cap)
    hard = 0.38

    vecs, grids, acts, colls, gds, gds_pre, eps_ = [], [], [], [], [], [], []
    q_acts, q_vals = [], []   # (N, 7) exact-action Q targets at mined states
    n_cons = 0

    for ep in range(args.episodes):
        obs = env.reset(seed=5_000_000 + ep)
        tracker = ObstacleTracker(dt=0.1)
        tracker.update(obs["detections"])
        done, step = False, 0
        while not done and step < 1200:
            state = build_state(obs, tracker)
            a_wm = wm.act(state)              # LEARNER drives
            a_mpc = mpc.act(state)
            vec = state["vec"]
            v0 = float(vec[3])
            goal_dir = np.array([vec[2], vec[1]])
            goal_dist = vec[0] * 10.0

            if a_wm != a_mpc and a_wm < 7 and a_mpc < 7:
                Q = np.array([q_value(scorer, state, a, v0, goal_dir, goal_dist, hard)
                              for a in PRIMS])
                dQ = Q[a_mpc] - Q[a_wm]
                if dQ > DELTA:               # consequential disagreement
                    n_cons += 1
                    vecs.append(vec); grids.append(state["grid"])
                    acts.append(a_mpc); colls.append(0.0)
                    gds_pre.append(env._goal_dist()); gds.append(env._goal_dist())
                    eps_.append(ep)
                    q_acts.append(np.array(PRIMS)); q_vals.append(Q.astype(np.float32))

            d_pre = env._goal_dist()
            obs, _r, done, info = env.step(a_wm)   # learner's own trajectory
            tracker.update(obs["detections"])
            # standard transition under learner visitation
            vecs.append(vec); grids.append(state["grid"])
            acts.append(a_mpc); colls.append(float(info["collision"]))
            gds_pre.append(d_pre); gds.append(info["goal_dist"]); eps_.append(ep)
            q_acts.append(np.full(7, -1)); q_vals.append(np.full(7, np.nan, np.float32))
            step += 1
        if (ep + 1) % 25 == 0:
            print(f"  {ep+1}/{args.episodes} consequential={n_cons} steps={len(vecs)}",
                  flush=True)

    np.savez_compressed(args.out,
        vec=np.asarray(vecs, dtype=np.float32),
        grid=np.asarray(grids, dtype=np.float32),
        action=np.asarray(acts, dtype=np.int64),
        collision=np.asarray(colls, dtype=np.float32),
        goal_dist=np.asarray(gds, dtype=np.float32),
        goal_dist_pre=np.asarray(gds_pre, dtype=np.float32),
        episode=np.asarray(eps_, dtype=np.int64),
        q_actions=np.asarray(q_acts, dtype=np.int64),
        q_values=np.asarray(q_vals, dtype=np.float32))
    print(f"saved {args.out}: {len(vecs):,} steps, {n_cons} consequential "
          f"disagreements", flush=True)


if __name__ == "__main__":
    main()
