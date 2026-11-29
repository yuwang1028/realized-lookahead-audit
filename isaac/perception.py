"""Depth-camera perception for the Isaac bridge — pure numpy, no Isaac API.

Turns a forward depth image into the two things every controller consumes:
a pseudo-scan (same N_BEAMS layout as the lidar; outside the field of view
= max range, i.e. unseen is treated as free — the honest blind spot) and
hazard detections (clusters of in-FOV points above the floor). Detections
carry NO ids and NO velocity; `DetectionAssociator` assigns ids by nearest
neighbour and estimates velocity by finite differences, so the controllers'
tracker sees the same dict schema as before. The same associator strips the
privileged true velocity from lidar-mode detections (`--est-vel`) so both
sensors are compared on equal footing.

Robot frame: x forward, y left, z up. Camera optical axis = robot +x.
"""
from __future__ import annotations

import numpy as np

HFOV_DEG = 87.0          # RealSense D435 depth HFOV
IMG_W, IMG_H = 160, 120
CAM_HEIGHT = 0.55        # mount height above ground (m)
CAM_FWD = 0.30           # mount offset forward of chassis origin (m)
Z_KEEP = (0.10, 1.50)    # drop floor / ceiling returns
CELL = 0.25              # clustering cell (m)
MIN_PTS = 3              # min points per cluster
MAX_EXTENT = 1.0         # clusters wider than this are walls/boxes, not movers
GATE = 1.0               # association gate (m)


def intrinsics(w: int = IMG_W, h: int = IMG_H, hfov_deg: float = HFOV_DEG):
    fx = (w / 2.0) / np.tan(np.deg2rad(hfov_deg) / 2.0)
    return fx, fx, (w - 1) / 2.0, (h - 1) / 2.0


def add_depth_noise(depth: np.ndarray, rng: np.random.Generator,
                    rel_std: float = 0.01, dropout: float = 0.01) -> np.ndarray:
    """RealSense-style: std ~1% of range, plus random invalid pixels."""
    d = depth + rng.normal(0.0, rel_std, depth.shape) * depth
    drop = rng.random(depth.shape) < dropout
    d[drop] = 0.0
    return d


def depth_to_points(depth: np.ndarray, max_range: float,
                    min_range: float = 0.3, K=None) -> np.ndarray:
    """(H,W) distance-to-image-plane -> (N,3) robot-frame points.
    K: the camera's ACTUAL 3x3 intrinsics (read back from Isaac). Assuming
    the nominal 87° instead displaced far points at the FOV edge by
    0.5-0.9 m and spawned phantom clusters off the walls."""
    h, w = depth.shape
    if K is not None:
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    else:
        fx, fy, cx, cy = intrinsics(w, h)
    z = np.asarray(depth, dtype=np.float64)
    valid = np.isfinite(z) & (z > min_range) & (z < max_range)
    v, u = np.nonzero(valid)
    d = z[v, u]
    x_fwd = d + CAM_FWD
    y_left = -(u - cx) / fx * d
    z_up = -(v - cy) / fy * d + CAM_HEIGHT
    pts = np.stack([x_fwd, y_left, z_up], axis=1)
    keep = (pts[:, 2] > Z_KEEP[0]) & (pts[:, 2] < Z_KEEP[1])
    return pts[keep]


def points_to_scan(pts: np.ndarray, n_beams: int, max_range: float,
                   hfov_deg: float = HFOV_DEG) -> np.ndarray:
    """Min range per azimuth bin; bins match build_state's
    linspace(-pi, pi, n, endpoint=False) layout. Outside FOV -> max_range."""
    scan = np.full(n_beams, max_range, dtype=np.float32)
    if len(pts) == 0:
        return scan
    az = np.arctan2(pts[:, 1], pts[:, 0])
    r = np.hypot(pts[:, 0], pts[:, 1])
    half = np.deg2rad(hfov_deg) / 2.0
    m = np.abs(az) <= half
    if not m.any():
        return scan
    width = 2 * np.pi / n_beams
    idx = np.floor((az[m] + np.pi) / width).astype(int) % n_beams
    np.minimum.at(scan, idx, r[m].astype(np.float32))
    return scan


def cluster_detections(pts: np.ndarray, max_range: float) -> list[np.ndarray]:
    """Robot-frame 2-D centroids of compact in-FOV clusters (movers)."""
    if len(pts) == 0:
        return []
    xy = pts[:, :2]
    r = np.hypot(xy[:, 0], xy[:, 1])
    xy = xy[r < max_range]
    if len(xy) == 0:
        return []
    cells = np.floor(xy / CELL).astype(int)
    key = {}
    for i, c in enumerate(map(tuple, cells)):
        key.setdefault(c, []).append(i)
    seen, out = set(), []
    for c0 in key:
        if c0 in seen:
            continue
        comp, stack = [], [c0]
        seen.add(c0)
        while stack:
            c = stack.pop()
            comp.extend(key[c])
            # 8-connectivity: a cube's two visible faces otherwise land in
            # diagonally-touching cells and split into two "movers".
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (c[0] + dx, c[1] + dy)
                    if nb in key and nb not in seen:
                        seen.add(nb); stack.append(nb)
        if len(comp) < MIN_PTS:
            continue
        p = xy[comp]
        ext = p.max(axis=0) - p.min(axis=0)
        if ext.max() > MAX_EXTENT:
            continue
        out.append(p.mean(axis=0))
    # merge centroids closer than one mover diameter (same object)
    merged = []
    for c in sorted(out, key=lambda q: np.hypot(*q)):
        for m in merged:
            if np.linalg.norm(m - c) < 0.6:
                break
        else:
            merged.append(c)
    return merged


# The id/velocity associator lives in perception_assoc.py (persistent ids;
# the first version here deleted unseen tracks and spawned ghosts).
from perception_assoc import DetectionAssociator  # noqa: E402,F401
