"""Paper visuals from Isaac: (1) a 3/4 overview render of the corridor with
the Carter robot, boxes and movers; (2) a close-up of the funnel at x≈8-9.5
with a mover entering from the robot's blind side; (3) the robot's own
forward depth-camera view at that moment. Runs the plain MPC at FOV 87 so
the robot reaches the funnel.
  xvfb-run -a ~/isaac-venv/bin/python render_scene.py --out ~/viz
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np

from ops import OPS


def look_quat(pos, look_at):
    from isaacsim.core.utils.rotations import euler_angles_to_quat
    pos, look_at = np.asarray(pos, float), np.asarray(look_at, float)
    d = look_at - pos
    yaw = np.degrees(np.arctan2(d[1], d[0]))
    pitch = -np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))
    return euler_angles_to_quat(np.array([0.0, pitch, yaw]), degrees=True)


def viewer(prim_path, pos, look_at, res=(1600, 900)):
    from isaacsim.sensors.camera import Camera
    return Camera(prim_path=prim_path, position=np.asarray(pos, float),
                  orientation=look_quat(pos, look_at), resolution=res)


def set_wide(cam, focal_mm=10.0):
    """Default Isaac camera is ~40° — too narrow for a 4 m corridor; 10 mm
    on a 20.955 mm aperture gives ~93° HFOV. Call after initialize()."""
    cam.set_horizontal_aperture(20.955)
    cam.set_focal_length(focal_mm)


def chase(cam, pose, back=3.0, up=2.4, ahead=1.5):
    """Place `cam` behind and above the robot, looking past it down its
    heading — the robot sits lower-centre, the gap and the mover ahead."""
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    h = np.array([np.cos(yaw), np.sin(yaw)])
    pos = np.array([x - back * h[0], y - back * h[1], up])
    look = np.array([x + ahead * h[0], y + ahead * h[1], 0.3])
    cam.set_world_pose(position=pos, orientation=look_quat(pos, look))


def save_rgb(cam, path):
    from PIL import Image
    rgba = np.asarray(cam.get_rgba())
    if rgba.ndim == 3 and rgba.shape[2] >= 3:
        Image.fromarray(rgba[:, :, :3].astype(np.uint8)).save(path)
        print("saved", path, rgba.shape, flush=True)
    else:
        print("no rgb frame for", path, flush=True)


def save_depth(env, path):
    from PIL import Image
    img = env.cam.get_current_frame().get("distance_to_image_plane")
    if img is None:
        print("no depth frame", flush=True); return
    d = np.nan_to_num(np.asarray(img, float), nan=0.0, posinf=0.0)
    d = np.clip(d / 8.0, 0, 1)
    Image.fromarray((255 * (1 - d)).astype(np.uint8)).resize((640, 480), Image.NEAREST).save(path)
    print("saved", path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, default=3)
    ap.add_argument("--out", type=str, default=os.path.expanduser("~/viz"))
    ap.add_argument("--seed", type=int, default=1_000_000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    op = OPS[args.op]
    # Boot the app ourselves with the real-time ray-traced renderer (the
    # bridge's default boot is physics-only headless; RGB came out black).
    import bridge as _bridge
    from isaacsim import SimulationApp
    _bridge._app = SimulationApp({"headless": True, "renderer": "RayTracedLighting",
                                  "width": 1600, "height": 900})
    from bridge import IsaacNavEnv
    from drwm.controller import MPCController
    from drwm.state import ObstacleTracker, build_state

    env = IsaacNavEnv(op, seed=0, sensor="depth")      # robot depth cam available
    # Lights: the default ground plane carries none bright enough for RGB.
    from isaacsim.core.utils.prims import create_prim
    create_prim("/World/SunLight", "DistantLight",
                attributes={"inputs:intensity": 900.0, "inputs:angle": 2.0},
                orientation=np.array([0.924, 0.383, 0.0, 0.0]))
    create_prim("/World/DomeLight", "DomeLight", attributes={"inputs:intensity": 250.0})
    # Walls are 2.5 m tall: the overview must look OVER them (z=10 clears
    # the near wall at 3.2 m), and the funnel close-up sits INSIDE the
    # corridor behind the robot.
    # down-corridor perspective from above the start, inside the wall line
    cam_over = viewer("/World/viewer_over", pos=(-2.5, 2.0, 7.5), look_at=(9.0, 2.0, 0.3))
    cam_fun = viewer("/World/viewer_funnel", pos=(5.0, 1.0, 1.9), look_at=(9.2, 2.2, 0.5))
    cam_top = viewer("/World/viewer_top", pos=(10.0, 2.0, 14.0), look_at=(10.0, 2.0001, 0.0))
    for c in (cam_over, cam_fun, cam_top):
        c.initialize()
        set_wide(c)
    mpc = MPCController(horizon=25, brake=float(op.brake_limit), accel=1.0,
                        robot_radius=0.30, speed_scale=op.speed_cap)

    obs = env.reset(seed=args.seed)
    for _ in range(25):            # let the ray-traced image accumulate
        env.world.render()
    save_rgb(cam_over, os.path.join(args.out, "overview_t0.png"))
    save_rgb(cam_top, os.path.join(args.out, "top_t0.png"))

    tracker = ObstacleTracker(dt=0.1); tracker.update(obs["detections"])
    done, step = False, 0
    best = None   # moment when a mover is nearest the robot while robot in funnel
    while not done and step < 400:
        state = build_state(obs, tracker)
        obs, _, done, info = env.step(mpc.act(state)); tracker.update(obs["detections"])
        pose = env._pose2d()
        dmin = min(float(np.linalg.norm(m["pos"] - pose[:2])) for m in env.movers)
        if 6.5 < pose[0] < 9.5 and (best is None or dmin < best[0]):
            best = (dmin, step)
            chase(cam_fun, pose)
            for _ in range(20):
                env.world.render()
            save_rgb(cam_fun, os.path.join(args.out, "funnel_closeup.png"))
            save_rgb(cam_over, os.path.join(args.out, "overview_funnel.png"))
            save_rgb(cam_top, os.path.join(args.out, "top_funnel.png"))
            save_depth(env, os.path.join(args.out, "robot_depth_view.png"))
            with open(os.path.join(args.out, "funnel_moment.txt"), "w") as f:
                f.write(f"step {step} robot ({pose[0]:.2f},{pose[1]:.2f}) yaw {np.degrees(pose[2]):.0f} "
                        f"nearest mover {dmin:.2f} m movers "
                        f"{[np.round(m['pos'],2).tolist() for m in env.movers]}\n")
        step += 1
    print("episode end:", "success" if info["success"] else "collision" if info["collision"] else "timeout",
          "at step", step, "best funnel moment", best, flush=True)


if __name__ == "__main__":
    main()
