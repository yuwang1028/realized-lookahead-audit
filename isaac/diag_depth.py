"""Diagnose the depth-perception path inside Isaac: compare the depth-derived
pseudo-scan against the real lidar scan at the same pose, dump stats, save
the depth image. Run on the instance:
  xvfb-run -a ~/isaac-venv/bin/python diag_depth.py --op 2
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
    ap.add_argument("--op", type=int, default=2)
    args = ap.parse_args()
    from bridge import IsaacNavEnv, N_BEAMS, MAX_RANGE
    from perception import depth_to_points, points_to_scan, cluster_detections

    env = IsaacNavEnv(OPS[args.op], seed=0, sensor="depth")
    obs = env.reset(seed=1_000_000)
    for k in range(4):
        if k:
            obs, _, done, info = env.step(0)   # forward
        pose = env._pose2d()
        frame = env.cam.get_current_frame()
        img = frame.get("distance_to_image_plane")
        img = None if img is None else np.asarray(img, dtype=np.float64)
        lid = np.asarray(env._lidar_if.get_linear_depth_data(env._lidar_path),
                         dtype=np.float32).reshape(-1)[:N_BEAMS]
        lid = np.clip(np.nan_to_num(lid, nan=MAX_RANGE), 0, MAX_RANGE)
        print(f"\n--- step {k}  pose x={pose[0]:.2f} y={pose[1]:.2f} yaw={np.degrees(pose[2]):.1f} ---")
        if img is None:
            print("depth frame: None"); continue
        fin = np.isfinite(img) & (img > 0)
        print(f"depth img shape {img.shape}  finite {fin.mean():.2%}  "
              f"min {img[fin].min() if fin.any() else -1:.2f}  "
              f"median {np.median(img[fin]) if fin.any() else -1:.2f}  "
              f"max {img[fin].max() if fin.any() else -1:.2f}")
        # row profile: top / middle / bottom rows median depth (floor should be near at bottom)
        H = img.shape[0]
        for name, r in (("top", 5), ("mid", H // 2), ("bottom", H - 6)):
            row = img[r]; f = np.isfinite(row) & (row > 0)
            print(f"  row {name:6s}: median {np.median(row[f]) if f.any() else -1:.2f}  finite {f.mean():.0%}")
        pts = depth_to_points(img, MAX_RANGE)
        scan = points_to_scan(pts, N_BEAMS, MAX_RANGE)
        fwd = N_BEAMS // 2   # bin for azimuth 0 is index n/2 (linspace -pi..pi)
        sl = slice(fwd - 9, fwd + 10)   # ±45°
        print(f"points kept {len(pts)}  z range [{pts[:,2].min() if len(pts) else 0:.2f},{pts[:,2].max() if len(pts) else 0:.2f}]")
        print("pseudo-scan ±45°:", np.round(scan[sl], 1))
        print("lidar       ±45°:", np.round(lid[sl], 1))
        print("dets:", [np.round(d["pos"], 2).tolist() for d in obs["detections"]],
              " movers:", [np.round(m["pos"], 2).tolist() for m in env.movers])
        print("clusters(robot frame):", [np.round(c, 2).tolist() for c in cluster_detections(pts, MAX_RANGE)])
    try:
        from PIL import Image
        d = np.nan_to_num(img, nan=0.0, posinf=0.0); d = np.clip(d / 8.0, 0, 1)
        Image.fromarray((255 * (1 - d)).astype(np.uint8)).save(os.path.expanduser("~/depth_frame.png"))
        print("saved ~/depth_frame.png")
    except Exception as e:  # noqa: BLE001
        print("png save failed:", e)


if __name__ == "__main__":
    main()
