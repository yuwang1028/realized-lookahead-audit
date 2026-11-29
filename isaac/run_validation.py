"""Isaac Q1 validation — one operating point per process (SimulationApp is a
process singleton). Drive with:
    for i in 0 1 2 3; do xvfb-run -a python run_validation.py --op $i; done
    python aggregate.py            # ordering verdict
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np

from ops import OPS


def calibrate(env, runs=12):
    """Hard-stop runs on the live env: fit v_max and a_brake. Both
    controllers receive these constants (fairness)."""
    stops = []
    for r in range(runs):
        env.reset(seed=77_000 + r)
        v_peak = 0.0
        for _ in range(40):
            obs, _, done, _ = env.step(0)
            v_peak = max(v_peak, float(obs["vel"][0]))
            if done:
                break
        x0 = obs["pose"][:2].copy()
        for _ in range(80):
            obs, _, done, _ = env.step(4)
            if float(obs["vel"][0]) < 0.03 or done:
                break
        d = float(np.linalg.norm(obs["pose"][:2] - x0))
        if v_peak > 0.05 and d > 1e-3:
            stops.append((v_peak, d))
    v = float(np.mean([s[0] for s in stops]))
    d = float(np.mean([s[1] for s in stops]))
    a_brake = v * v / (2 * d)
    print(f"calibrated: v_max={v:.2f} m/s  d_stop={d:.2f} m  a_brake={a_brake:.2f} m/s^2",
          flush=True)
    return v, a_brake


def _mover_visibility(env, pose):
    """Ground-truth distance and detection flag per mover, by the SAME rule
    _observe uses (range, line of sight, angular sector)."""
    half = np.deg2rad(env.fov_deg) / 2.0
    out = []
    for m in env.movers:
        rel = m["pos"] - pose[:2]
        dist = float(np.linalg.norm(rel))
        seen = dist <= env.cfg.detect_range and bool(env._los(pose[:2], m["pos"]))
        if seen and env.fov_deg < 360.0:
            b = (np.arctan2(rel[1], rel[0]) - pose[2] + np.pi) % (2 * np.pi) - np.pi
            seen = abs(b) <= half
        out.append((dist, bool(seen)))
    return out


def _visibility_summary(hist, info, op, dt=0.1):
    """Pre-registered (PAPER_EVIDENCE, Q2 observability analysis): critical
    moment t*, critical hazard h*, decision moment t_c = t* - L, stratum of
    h* at t_c, first detection, pre-commitment detection."""
    import math
    D = np.array([[d for d, _ in step] for step in hist])          # (T, M)
    S = np.array([[s for _, s in step] for step in hist], bool)    # (T, M)
    if D.size == 0:
        return {}
    t_star = len(D) - 1 if info["collision"] else int(np.argmin(D.min(axis=1)))
    h_star = int(np.argmin(D[t_star]))
    L = int(math.ceil((0.25 + float(op.speed_cap) / float(op.brake_limit)) / dt))
    t_c = max(0, t_star - L)
    seen_before = S[:t_c, h_star].any() if t_c > 0 else False
    seen_at = bool(S[t_c, h_star])
    stratum = "visible" if seen_at else "previously_seen" if seen_before else "never_seen"
    first = np.where(S[:, h_star])[0]
    return {"t_star": t_star, "h_star": h_star, "t_c": t_c, "L": L, "stratum": stratum,
            "pre_commit_detected": bool(seen_at or seen_before),
            "first_detect_step": int(first[0]) if len(first) else None,
            "first_detect_dist": float(D[first[0], h_star]) if len(first) else None,
            "dist_at_tc": float(D[t_c, h_star]), "dist_at_tstar": float(D[t_star, h_star]),
            "frac_steps_seen_before_tc": float(S[:t_c + 1, h_star].mean())}


def run(env, op, controller, needs_obs, episodes, seed=1_000_000, log_vis=False):
    import time as _time
    from drwm.state import ObstacleTracker, build_state
    from drwm.metrics import bootstrap_ci
    rows, colls, touts, vis_rows, lat_rows = [], [], [], [], []
    for ep in range(episodes):
        obs = env.reset(seed=seed + ep)
        if hasattr(controller, "reset"):
            controller.reset()
        tracker = ObstacleTracker(dt=0.1)
        tracker.update(obs["detections"])
        done, step, action = False, 0, 4
        hist, lats = [], []
        while not done:
            if log_vis:
                hist.append(_mover_visibility(env, env._pose2d()))
            if step % op.replan_interval == 0:
                state = build_state(obs, tracker)
                t0 = _time.perf_counter()
                action = controller.act(state, obs) if needs_obs else controller.act(state)
                lats.append((_time.perf_counter() - t0) * 1e3)
            obs, _, done, info = env.step(action)
            tracker.update(obs["detections"])
            step += 1
        rows.append(float(info["success"]))
        colls.append(float(info["collision"]))
        touts.append(float(info["timeout"]))
        lat_rows.append(float(np.mean(lats)) if lats else 0.0)
        if log_vis:
            v = _visibility_summary(hist, info, op); v["success"] = float(info["success"])
            v["collision"] = float(info["collision"]); v["steps"] = step
            vis_rows.append(v)
        if (ep + 1) % 10 == 0:
            print(f"  ep {ep+1}/{episodes} running success "
                  f"{np.mean(rows):.2f}  coll {np.mean(colls):.2f}  "
                  f"timeout {np.mean(touts):.2f}", flush=True)
    arr = np.array(rows)
    lo, hi = bootstrap_ci(arr)
    out = {"success": float(arr.mean()), "ci": [lo, hi], "n": len(arr),
           "collision": float(np.mean(colls)), "timeout": float(np.mean(touts)),
           "episodes": rows, "decide_ms_mean": float(np.mean(lat_rows))}
    if log_vis:
        out["visibility"] = vis_rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, required=True)
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--sensor", type=str, default="lidar", choices=["lidar", "depth"])
    ap.add_argument("--est-vel", action="store_true",
                    help="lidar mode: estimate mover velocity instead of "
                         "reading it (fair vs depth)")
    ap.add_argument("--depth-noise", action="store_true")
    ap.add_argument("--tag", type=str, default="",
                    help="suffix for results/isaac_q1_op{op}{tag}.json")
    ap.add_argument("--fov", type=float, default=360.0,
                    help="lidar-path field of view in degrees (Experiment 3)")
    ap.add_argument("--governor", action="store_true",
                    help="Rule A sensor-horizon speed cap (env-level, both)")
    ap.add_argument("--rotate-escape", action="store_true",
                    help="Rule B rotate-to-look wrapper on MPC")
    ap.add_argument("--replan", type=int, default=0,
                    help="override op.replan_interval (0 = keep)")
    ap.add_argument("--log-visibility", action="store_true",
                    help="per-episode hazard visibility summary + decide latency (Q2 analysis)")
    ap.add_argument("--skip-reactive", action="store_true",
                    help="ablation cells: run MPC only (reactive unchanged by rotate-to-look)")
    ap.add_argument("--skip-mpc", action="store_true", help="reactive-variant cells: run the variant only")
    ap.add_argument("--reactive-variant", type=str, default="hold",
                    choices=["hold", "naive", "hold-margin", "dwa", "vo"],
                    help="Experiment A: hold = deployed (react_time 0.15+hold); naive = 0.15 regardless of "
                         "hold; hold-margin = hold + robot_radius 0.60; dwa = DWAController at the OP "
                         "interval; vo = VOController at the OP interval")
    ap.add_argument("--rotate-escape-reactive", action="store_true",
                    help="Experiment D: rotate-to-look wrapper on the reactive instrument too")
    args = ap.parse_args()
    op = OPS[args.op]
    if args.replan > 0:
        op.replan_interval = args.replan
    print(f"=== {op.name}  sensor={args.sensor} est_vel={args.est_vel} "
          f"noise={args.depth_noise} fov={args.fov} governor={args.governor} "
          f"rotate_escape={args.rotate_escape} replan={op.replan_interval} ===",
          flush=True)

    from bridge import IsaacNavEnv
    from drwm.baselines import ReactiveController
    from drwm.controller import MPCController

    env = IsaacNavEnv(op, seed=0, sensor=args.sensor, est_vel=args.est_vel,
                      depth_noise=args.depth_noise, fov_deg=args.fov,
                      governor=args.governor)
    # Controllers use the KNOWN command-ramp decel (real robots know their
    # motor-controller setting); empirical hard-stop calibration is kept as
    # a fidelity check but only where the runway permits (slow OPs measured
    # 3.13/3.11 vs nominal 3.0; fast OPs crash into scenery mid-run and
    # produce garbage — the a_brake=54 incident).
    v_max, a_brake_meas = calibrate(env)
    a_brake = float(op.brake_limit)

    hold_rt = 0.15 + op.replan_interval * 0.1
    needs_obs_rea = True
    if args.reactive_variant == "hold":
        rea = ReactiveController(brake=a_brake, robot_radius=0.45, react_time=hold_rt)
    elif args.reactive_variant == "naive":
        rea = ReactiveController(brake=a_brake, robot_radius=0.45, react_time=0.15)
    elif args.reactive_variant == "hold-margin":
        rea = ReactiveController(brake=a_brake, robot_radius=0.60, react_time=hold_rt)
    elif args.reactive_variant == "dwa":
        from drwm.controller import DWAController
        rea = DWAController(brake=a_brake, accel=1.0, robot_radius=0.30, speed_scale=op.speed_cap)
        needs_obs_rea = False
    else:
        from drwm.controller import VOController
        rea = VOController(brake=a_brake, accel=1.0, robot_radius=0.30, speed_scale=op.speed_cap)
        needs_obs_rea = False
    if args.rotate_escape_reactive:
        from aware import RotateToLookMPC
        rea = RotateToLookMPC(rea)
    # Horizon covers actuation transients: ramped accel needs ~2.5 s
    # for maneuver arcs to show real progress (the Q2 lesson, actuator-side).
    mpc = MPCController(horizon=25, brake=a_brake, accel=1.0, robot_radius=0.30,
                        speed_scale=op.speed_cap)
    if args.rotate_escape:
        from aware import RotateToLookMPC
        mpc = RotateToLookMPC(mpc)
    if args.skip_reactive:
        r = {"success": float("nan"), "ci": [None, None], "n": 0, "collision": float("nan"),
             "timeout": float("nan"), "episodes": [], "skipped": True}
    else:
        r = run(env, op, rea, needs_obs_rea, args.episodes, log_vis=args.log_visibility)
        print(f"reactive[{args.reactive_variant}]: {r['success']:.2f} {r['ci']}", flush=True)
    if args.skip_mpc:
        m = {"success": float("nan"), "ci": [None, None], "n": 0, "collision": float("nan"),
             "timeout": float("nan"), "episodes": [], "skipped": True}
    else:
        m = run(env, op, mpc, False, args.episodes, log_vis=args.log_visibility)
        print(f"mpc:      {m['success']:.2f} {m['ci']}", flush=True)

    os.makedirs("results", exist_ok=True)
    out = {"op": op.name, "prediction": op.prediction,
           "sensor": args.sensor, "est_vel": args.est_vel or args.sensor == "depth",
           "depth_noise": args.depth_noise, "fov": args.fov,
           "governor": args.governor, "rotate_escape": args.rotate_escape,
           "reactive_variant": args.reactive_variant, "rotate_escape_reactive": args.rotate_escape_reactive,
           "replan_interval": op.replan_interval,
           "v_max": v_max, "a_brake": a_brake, "a_brake_measured": a_brake_meas,
           "reactive": r, "mpc": m,
           "gain": round(m["success"] - r["success"], 3)}
    with open(f"results/isaac_q1_op{args.op}{args.tag}.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"OP DONE gain={out['gain']:+.2f}", flush=True)


if __name__ == "__main__":
    main()
