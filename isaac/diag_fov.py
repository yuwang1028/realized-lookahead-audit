"""Trace the observability-aware instruments at a restricted FOV: does the
governor actually cap speed, does rotate-to-look actually trigger, and how
does the episode end?
  xvfb-run -a ~/isaac-venv/bin/python diag_fov.py --fov 87 --episodes 2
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
    ap.add_argument("--op", type=int, default=3)
    ap.add_argument("--fov", type=float, default=87.0)
    ap.add_argument("--episodes", type=int, default=2)
    args = ap.parse_args()
    op = OPS[args.op]
    from bridge import IsaacNavEnv, ACTIONS, N_BEAMS
    from drwm.controller import MPCController
    from drwm.baselines import ReactiveController
    from drwm.state import ObstacleTracker, build_state
    from aware import RotateToLookMPC

    env = IsaacNavEnv(op, seed=0, sensor="lidar", est_vel=True,
                      fov_deg=args.fov, governor=True)
    mpc = RotateToLookMPC(MPCController(horizon=25, brake=float(op.brake_limit), accel=1.0,
                                        robot_radius=0.30, speed_scale=op.speed_cap))
    rea = ReactiveController(brake=float(op.brake_limit), robot_radius=0.45,
                             react_time=0.15 + op.replan_interval * 0.1)
    for name, ctrl, needs_obs in (("mpc-aware", mpc, False), ("reactive-aware", rea, True)):
        for ep in range(args.episodes):
            obs = env.reset(seed=1_000_000 + ep)
            if hasattr(ctrl, "reset"):
                ctrl.reset()
            tracker = ObstacleTracker(dt=0.1); tracker.update(obs["detections"])
            done, step, action = False, 0, 4
            n_rot_escape, n_capped, n_stop = 0, 0, 0
            trace = []
            while not done:
                state = build_state(obs, tracker)
                action = ctrl.act(state, obs) if needs_obs else ctrl.act(state)
                v_cmd = ACTIONS[action][1] * op.speed_cap
                was_rot = getattr(ctrl, "rotating", False)
                obs, _, done, info = env.step(action)
                tracker.update(obs["detections"])
                v_exec = float(env._v_exec)
                c = N_BEAMS // 2; d_vis = float(env._last_scan[c-6:c+7].min())
                if was_rot: n_rot_escape += 1
                if v_cmd > 0 and v_exec < 0.9 * v_cmd - 0.05: n_capped += 1
                if action == 4: n_stop += 1
                if step % 25 == 0:
                    trace.append(f"t={step:4d} a={action} v_cmd={v_cmd:.2f} v_exec={v_exec:.2f} "
                                 f"d_vis={d_vis:.1f} rot={int(was_rot)} dets={len(obs['detections'])}")
                step += 1
            pose = env._pose2d()
            res = "SUCCESS" if info["success"] else "COLLISION" if info["collision"] else "TIMEOUT"
            print(f"\n=== {name} ep{ep}: {res} at step {step} pose ({pose[0]:.1f},{pose[1]:.1f}) | "
                  f"stop-steps {n_stop} rotate-escape-steps {n_rot_escape} governor-capped-steps {n_capped}")
            print("\n".join(trace[-8:]))


if __name__ == "__main__":
    main()
