"""Trace one full episode per controller in depth mode: where and how it
ends, side-bin parity between depth-derived scan and lidar.
  xvfb-run -a ~/isaac-venv/bin/python diag_depth_episode.py --op 2
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np

from ops import OPS


def nearest_wall(env, xy):
    segs = env._wall_segs_np
    best = 1e9
    for x0, y0, x1, y1 in segs:
        p, a, b = np.asarray(xy), np.array([x0, y0]), np.array([x1, y1])
        ab = b - a; t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
        best = min(best, float(np.linalg.norm(p - (a + t * ab))))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, default=2)
    ap.add_argument("--sensor", type=str, default="depth")
    ap.add_argument("--est-vel", action="store_true")
    ap.add_argument("--only", type=str, default="", help="reactive|mpc")
    ap.add_argument("--seed", type=int, default=1_000_000)
    args = ap.parse_args()
    op = OPS[args.op]
    from bridge import IsaacNavEnv, N_BEAMS, MAX_RANGE
    from drwm.baselines import ReactiveController
    from drwm.controller import MPCController
    from drwm.state import ObstacleTracker, build_state

    env = IsaacNavEnv(op, seed=0, sensor=args.sensor, est_vel=args.est_vel)
    print(f"### sensor={args.sensor} est_vel={env.est_vel} seed={args.seed}")
    rea = ReactiveController(brake=float(op.brake_limit), robot_radius=0.45,
                             react_time=0.15 + op.replan_interval * 0.1)
    mpc = MPCController(horizon=25, brake=float(op.brake_limit), accel=1.0,
                        robot_radius=0.30, speed_scale=op.speed_cap)
    for name, ctrl, needs_obs in (("reactive", rea, True), ("mpc", mpc, False)):
        if args.only and name != args.only:
            continue
        obs = env.reset(seed=args.seed)
        tracker = ObstacleTracker(dt=0.1); tracker.update(obs["detections"])
        done, step, action = False, 0, 4
        trace = []
        max_tracks = 0
        # --- id-churn hook: log every new id the associator creates ---
        if getattr(env, "_assoc", None) is not None:
            assoc = env._assoc
            orig_step, events = assoc.step, []
            cur = {"step": 0}

            def hooked(dets):
                before = assoc._next
                snap = {k: (tr["pred"].copy() if "pred" in tr else tr["pos"].copy(),
                            tr.get("unseen", 0.0)) for k, tr in assoc.tracks.items()}
                out = orig_step(dets)
                if assoc._next > before and len(events) < 15:
                    pose_ = env._pose2d()
                    for o in out:
                        if o["id"] > before:
                            mv = min(float(np.linalg.norm(m["pos"] - o["pos"])) for m in env.movers)
                            near = min(((float(np.linalg.norm(p - o["pos"])), k, age)
                                        for k, (p, age) in snap.items()), default=(None, None, None))
                            rel = o["pos"] - pose_[:2]
                            events.append(f"NEWID t={cur['step']} id={o['id']} det@({o['pos'][0]:.2f},{o['pos'][1]:.2f}) "
                                          f"r={np.linalg.norm(rel):.2f} nearest_mover={mv:.2f} "
                                          f"n_dets={len(dets)} nearest_track={near[0] if near[0] is None else round(near[0],2)} "
                                          f"(id {near[1]}, unseen {near[2] if near[2] is None else round(near[2],1)}s) "
                                          f"tracks_alive={len(snap)}")
                return out
            assoc.step = hooked
        else:
            events = []
        while not done:
            cur["step"] = step
            max_tracks = max(max_tracks, len(tracker.tracks))
            if step % op.replan_interval == 0:
                state = build_state(obs, tracker)
                action = ctrl.act(state, obs) if needs_obs else ctrl.act(state)
            obs, _, done, info = env.step(action)
            tracker.update(obs["detections"])
            pose = env._pose2d()
            if step % 10 == 0 or done:
                lid = np.clip(np.nan_to_num(np.asarray(
                    env._lidar_if.get_linear_depth_data(env._lidar_path),
                    dtype=np.float32).reshape(-1)[:N_BEAMS], nan=MAX_RANGE), 0, MAX_RANGE)
                side = N_BEAMS // 4   # +90° bin
                tr_s = ""
                if tracker.tracks:
                    tr = min(tracker.tracks.values(),
                             key=lambda t: np.linalg.norm(t["pos"] - pose[:2]))
                    tr_s = (f" trk n={len(tracker.tracks)} d={np.linalg.norm(tr['pos']-pose[:2]):.1f}"
                            f" |v|={np.linalg.norm(tr['vel']):.2f} unc={tr['unc']:.2f}")
                trace.append(f"t={step:3d} a={action} x={pose[0]:.2f} y={pose[1]:.2f} "
                             f"yaw={np.degrees(pose[2]):5.0f} scan+90={obs['scan'][N_BEAMS//2+side]:.1f}/"
                             f"lid{lid[N_BEAMS//2+side]:.1f} dets={len(obs['detections'])}{tr_s}")
            step += 1
        pose = env._pose2d()
        mv = min(float(np.linalg.norm(m["pos"] - pose[:2])) for m in env.movers)
        lid = np.clip(np.nan_to_num(np.asarray(
            env._lidar_if.get_linear_depth_data(env._lidar_path),
            dtype=np.float32).reshape(-1)[:N_BEAMS], nan=MAX_RANGE), 0, MAX_RANGE)
        c = N_BEAMS // 2
        print(f"FINAL fwd±60° scan : {np.round(obs['scan'][c-12:c+13], 1).tolist()}")
        print(f"FINAL fwd±60° lidar: {np.round(lid[c-12:c+13], 1).tolist()}")
        print(f"FINAL min scan {obs['scan'].min():.2f}  min lidar {lid.min():.2f}  "
              f"tracks {len(tracker.tracks)}")
        ids_created = getattr(env, "_assoc", None) and env._assoc._next - 1000
        print(f"GHOSTS max simultaneous tracks {max_tracks} (movers {len(env.movers)}); "
              f"ids created by associator {ids_created}")
        print("\n".join(events))
        print(f"\n=== {name}: {'SUCCESS' if info['success'] else 'COLLISION' if info['collision'] else 'TIMEOUT'} "
              f"at step {step} pose ({pose[0]:.2f},{pose[1]:.2f}) nearest wall {nearest_wall(env, pose[:2]):.2f} m "
              f"nearest mover {mv:.2f} m ===")
        print("\n".join(trace[-12:]))


if __name__ == "__main__":
    main()
