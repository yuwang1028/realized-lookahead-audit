"""Persistent-id detection associator (replaces the first version, which
deleted unseen tracks and re-created a mover under a new id every time it
re-entered the field of view — 28 simultaneous tracks for 2 movers, 49 ids
in one episode; the controllers' tracker then held a cloud of coasting
ghosts and the MPC froze).

Tracks persist while unseen, coasting at their last velocity, and a
re-detection is matched to the PREDICTED position with a gate that widens
with unseen age. Velocity is a finite difference over the interval since
the track was last SEEN, EMA-smoothed. Only currently-seen detections are
emitted (the controllers' ObstacleTracker does its own coasting, as in
lidar mode); the associator's sole job is id persistence and velocity.
Lidar-mode detections carrying true ids keep them; only velocity is
estimated — identical behaviour to before.
"""
from __future__ import annotations

import numpy as np

GATE0 = 1.0          # association gate at zero unseen age (m)
GATE_GROW = 1.5      # gate widening per second unseen (m/s) — hazard-speed
                     # scale: a first-seen track has v=0 and cannot coast,
                     # so the gate must cover what a mover can travel
MAX_UNSEEN = 4.0     # drop a track unseen longer than this (s)


class DetectionAssociator:
    def __init__(self, dt: float, radius: float = 0.35, alpha: float = 0.5):
        self.dt, self.radius, self.alpha = dt, radius, alpha
        self.tracks: dict[int, dict] = {}   # id -> pos, vel, unseen (s)
        self._next = 1000

    def reset(self):
        self.tracks = {}

    def step(self, dets: list[dict]) -> list[dict]:
        # coast every track by one step first; seen ones get overwritten
        for tr in self.tracks.values():
            tr["pred"] = tr["pos"] + tr["vel"] * (tr["unseen"] + self.dt)
        out, used = [], set()
        for d in sorted(dets, key=lambda d: d.get("id", 1 << 30)):
            pos = np.asarray(d["pos"], dtype=np.float64)
            tid = d.get("id")
            if tid is None:
                best, bd = None, None
                for k, tr in self.tracks.items():
                    if k in used:
                        continue
                    gate = GATE0 + GATE_GROW * tr["unseen"]
                    dist = float(np.linalg.norm(tr["pred"] - pos))
                    if dist < gate and (bd is None or dist < bd):
                        best, bd = k, dist
                tid = best if best is not None else self._new()
            if tid in self.tracks:
                tr = self.tracks[tid]
                gap = tr["unseen"] + self.dt
                raw = (pos - tr["pos"]) / gap
                vel = self.alpha * raw + (1 - self.alpha) * tr["vel"]
            else:
                vel = np.zeros(2)
            self.tracks[tid] = {"pos": pos, "vel": vel, "unseen": 0.0, "pred": pos}
            used.add(tid)
            out.append({"id": tid, "pos": pos.copy(), "vel": vel.copy(),
                        "radius": d.get("radius", self.radius)})
        for k in [k for k in self.tracks if k not in used]:
            self.tracks[k]["unseen"] += self.dt
            if self.tracks[k]["unseen"] > MAX_UNSEEN:
                del self.tracks[k]
        return out

    def _new(self) -> int:
        self._next += 1
        return self._next
