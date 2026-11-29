"""Compact world state s_t = [p, v, o, m, u, b] built from raw observations.

- p, v: goal-relative pose and commanded velocity
- o: up to K obstacle tracks maintained by a constant-velocity tracker whose
     uncertainty grows while a track is occluded
- m: egocentric occupancy grid from the lidar scan
- u: scalar observation-quality summary
- b: resource state (battery, time budget)
"""
from __future__ import annotations

import numpy as np

K_TRACKS = 4
# rel_x, rel_y, rel_vx, rel_vy, radius, uncertainty. Radius matters: it is
# the observable signature separating yielding pedestrians (r=0.3, stopping
# near them is safe — they curve around you) from non-yielding carts (r=0.4,
# you must evade). Without it the risk head learns the population average and
# freezes robots in front of carts.
TRACK_DIM = 6
GRID_SIZE = 16
GRID_EXTENT = 6.4  # meters, egocentric square [-3.2, 3.2]^2
GRID_DIM = GRID_SIZE * GRID_SIZE  # 256


def vec_dim(history_k: int = 0) -> int:
    """State vector length with k steps of action history appended.

    History exposes the hidden execution queue under actuation delay: the
    commands issued at t-1..t-k are world state the sensors cannot see, and
    without them the WM's Markov assumption is silently violated (the L2
    'delay specifically breaks learned WMs' boundary result)."""
    return 8 + K_TRACKS * TRACK_DIM + 2 * history_k


VEC_DIM = vec_dim(0)  # 32


class ObstacleTracker:
    """Constant-velocity tracks with linearly growing uncertainty when unseen."""

    def __init__(self, grow: float = 0.15, dt: float = 0.1):
        self.tracks: dict[int, dict] = {}
        self.grow = grow
        self.dt = dt

    def reset(self) -> None:
        self.tracks = {}

    def update(self, detections: list[dict], substeps: int = 1) -> None:
        seen = set()
        for det in detections:
            self.tracks[det["id"]] = {
                "pos": np.asarray(det["pos"], dtype=np.float64),
                "vel": np.asarray(det["vel"], dtype=np.float64),
                "radius": det["radius"],
                "unc": 0.05,
            }
            seen.add(det["id"])
        stale = []
        for tid, tr in self.tracks.items():
            if tid in seen:
                continue
            tr["pos"] = tr["pos"] + tr["vel"] * self.dt * substeps
            tr["unc"] += self.grow * self.dt * substeps
            if tr["unc"] > 1.5:
                stale.append(tid)
        for tid in stale:
            del self.tracks[tid]


def build_state(obs: dict, tracker: ObstacleTracker,
                action_history: list[int] | None = None) -> dict:
    """Returns {'vec': (vec_dim(k),), 'grid': (GRID_DIM,)} float32 arrays.

    action_history: most-recent-first list of the last k issued actions;
    appended as commanded (v, w) pairs. None/empty keeps the legacy layout.
    """
    pose = obs["pose"]
    goal = obs["goal"]
    theta = pose[2]
    rel_goal = goal - pose[:2]
    goal_dist = float(np.linalg.norm(rel_goal))
    goal_ang = np.arctan2(rel_goal[1], rel_goal[0]) - theta

    dropped_frac = float(np.mean(obs["beam_dropped"]))
    track_unc = np.mean([t["unc"] for t in tracker.tracks.values()]) if tracker.tracks else 0.0
    u = 0.5 * dropped_frac + 0.5 * min(float(track_unc), 1.0)

    k = len(action_history) if action_history else 0
    vec = np.zeros(vec_dim(k), dtype=np.float32)
    vec[0] = goal_dist / 10.0
    vec[1] = np.sin(goal_ang)
    vec[2] = np.cos(goal_ang)
    vec[3] = obs["vel"][0]
    vec[4] = obs["vel"][1]
    vec[5] = obs["battery"]
    vec[6] = 1.0 - obs["time_frac"]
    vec[7] = u

    # Tracks in robot frame, nearest first.
    rot = np.array([[np.cos(-theta), -np.sin(-theta)], [np.sin(-theta), np.cos(-theta)]])
    rows = []
    for tr in tracker.tracks.values():
        rp = rot @ (tr["pos"] - pose[:2])
        rv = rot @ tr["vel"]
        rows.append((float(np.linalg.norm(rp)),
                     [rp[0], rp[1], rv[0], rv[1], tr["radius"], tr["unc"]]))
    rows.sort(key=lambda r: r[0])
    for i, (_, row) in enumerate(rows[:K_TRACKS]):
        vec[8 + i * TRACK_DIM: 8 + (i + 1) * TRACK_DIM] = row

    # Egocentric occupancy grid from scan hit points (hits < max_range only).
    n = len(obs["scan"])
    beam_angles = np.linspace(-np.pi, np.pi, n, endpoint=False)
    hits = (obs["scan"] < 7.9) & ~obs["beam_dropped"]
    xs = obs["scan"] * np.cos(beam_angles)
    ys = obs["scan"] * np.sin(beam_angles)
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    half = GRID_EXTENT / 2
    cell = GRID_EXTENT / GRID_SIZE
    ix = np.floor((xs + half) / cell).astype(int)
    iy = np.floor((ys + half) / cell).astype(int)
    ok = hits & (ix >= 0) & (ix < GRID_SIZE) & (iy >= 0) & (iy < GRID_SIZE)
    grid[iy[ok], ix[ok]] = 1.0

    if k:
        from .envs.env import ACTIONS
        base = 8 + K_TRACKS * TRACK_DIM
        for i, a in enumerate(action_history):
            _, av, aw = ACTIONS[int(a)]
            vec[base + 2 * i] = av
            vec[base + 2 * i + 1] = aw

    return {"vec": vec, "grid": grid.reshape(-1)}
