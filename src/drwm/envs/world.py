"""2D world geometry: walls, layouts, and moving agents.

Coordinates are in meters, world frame. Walls are line segments
(x1, y1, x2, y2). Moving agents are circles following waypoint paths.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def rect(x: float, y: float, w: float, h: float) -> list[tuple[float, float, float, float]]:
    """Axis-aligned rectangle as 4 wall segments. (x, y) is the lower-left corner."""
    return [
        (x, y, x + w, y),
        (x + w, y, x + w, y + h),
        (x + w, y + h, x, y + h),
        (x, y + h, x, y),
    ]


@dataclass
class MovingAgent:
    """Circle agent following waypoints at constant speed, ping-pong between ends.

    avoid_radius > 0 gives pedestrian-like yielding: the agent freezes while
    the robot is that close (real humans do not blindly walk into a stopped
    robot). Carts use avoid_radius=0 and never yield — they stay dangerous.
    """

    waypoints: np.ndarray  # (W, 2)
    speed: float
    radius: float = 0.3
    start_delay: float = 0.0  # seconds before it starts moving (for blind-corner ambush)
    avoid_radius: float = 0.5
    pos: np.ndarray = field(default=None)
    vel: np.ndarray = field(default=None)
    _wp_idx: int = 1
    _direction: int = 1
    _t: float = 0.0

    def __post_init__(self):
        self.waypoints = np.asarray(self.waypoints, dtype=np.float64)
        self.pos = self.waypoints[0].copy()
        self.vel = np.zeros(2)

    def step(self, dt: float, robot_pos: np.ndarray | None = None) -> None:
        self._t += dt
        if self._t < self.start_delay:
            self.vel = np.zeros(2)
            return
        target = self.waypoints[self._wp_idx]
        to_target = target - self.pos
        dist = float(np.linalg.norm(to_target))
        if dist < 1e-6:
            self._advance_wp()
            self.vel = np.zeros(2)
            return
        desired = to_target / dist * self.speed
        # Pedestrian-like avoidance: curve around the robot instead of walking
        # straight into it (no deadlock-inducing freeze).
        if self.avoid_radius > 0 and robot_pos is not None:
            away = self.pos - robot_pos
            d_r = float(np.linalg.norm(away))
            zone = self.avoid_radius + self.radius + 0.3
            if 1e-6 < d_r < zone:
                desired = desired + away / d_r * self.speed * (zone - d_r) / zone * 2.0
                n = float(np.linalg.norm(desired))
                if n > self.speed:
                    desired = desired / n * self.speed
        self.vel = desired
        step_vec = desired * dt
        if float(np.linalg.norm(step_vec)) >= dist:
            self.pos = target.copy()
            self._advance_wp()
        else:
            self.pos = self.pos + step_vec

    def _advance_wp(self) -> None:
        nxt = self._wp_idx + self._direction
        if nxt < 0 or nxt >= len(self.waypoints):
            self._direction *= -1
            nxt = self._wp_idx + self._direction
        self._wp_idx = nxt


@dataclass
class Layout:
    name: str
    walls: np.ndarray  # (S, 4) segments
    bounds: tuple[float, float, float, float]  # xmin, ymin, xmax, ymax
    start_pose: np.ndarray  # (3,) x, y, theta
    goal: np.ndarray  # (2,)
    agents: list[MovingAgent]
    waypoints: np.ndarray = None  # (W, 2) guidance path ending at goal


def _finish(name, segs, bounds, start, goal, agents, waypoints=None) -> Layout:
    goal = np.asarray(goal, dtype=np.float64)
    if waypoints is None:
        waypoints = [goal]
    return Layout(
        name=name,
        walls=np.asarray(segs, dtype=np.float64),
        bounds=bounds,
        start_pose=np.asarray(start, dtype=np.float64),
        goal=goal,
        agents=agents,
        waypoints=np.asarray(waypoints, dtype=np.float64),
    )


def make_corridor(rng: np.random.Generator) -> Layout:
    """20m x 4m corridor with random boxes and oncoming pedestrians."""
    L, W = 20.0, 4.0
    segs = rect(0, 0, L, W)
    # 2-3 static boxes hugging alternating sides, forcing S-shaped paths.
    # Evenly-spaced slots with jitter keep every chicane physically passable
    # (unconstrained sampling can produce sub-robot-width diagonal gaps).
    n_boxes = int(rng.integers(2, 4))
    xs = np.linspace(4.0, L - 5.0, n_boxes) + rng.uniform(-0.7, 0.7, n_boxes)
    for i, bx in enumerate(xs):
        bw, bh = rng.uniform(0.8, 1.4), rng.uniform(1.2, 2.0)
        by = 0.0 if i % 2 == 0 else W - bh
        segs += rect(bx, by, bw, bh)
    # Oncoming pedestrians walking the corridor toward the robot.
    agents = []
    for _ in range(int(rng.integers(1, 3))):
        y = rng.uniform(0.8, W - 0.8)
        x0 = rng.uniform(L * 0.5, L - 2.0)
        wps = np.array([[x0, y], [2.0, rng.uniform(0.8, W - 0.8)]])
        agents.append(MovingAgent(wps, speed=rng.uniform(0.6, 1.2), start_delay=rng.uniform(0, 2)))
    start = [1.0, W / 2, 0.0]
    goal = [L - 1.0, W / 2]
    return _finish("corridor", segs, (0, 0, L, W), start, goal, agents)


def make_blind_corner(rng: np.random.Generator) -> Layout:
    """L-shaped corridor; an agent emerges from behind the corner."""
    W = 3.0
    # Horizontal arm: (0,0)-(12,W); vertical arm: (12-W,0)-(12,-9) going down... use up instead.
    # Arms: horizontal 12x3 then vertical 3x9 upward at the end.
    segs = [
        (0, 0, 12, 0),           # bottom of horizontal arm
        (0, W, 12 - W, W),       # top of horizontal arm (stops at inner corner)
        (12, 0, 12, 9),          # outer wall of vertical arm
        (12 - W, W, 12 - W, 9),  # inner wall of vertical arm
        (0, 0, 0, W),            # start cap
        (12 - W, 9, 12, 9),      # end cap
    ]
    # Ambush agent hidden in the vertical arm, walking down into the junction.
    ax = rng.uniform(12 - W + 0.6, 12 - 0.6)
    agents = [
        MovingAgent(
            np.array([[ax, rng.uniform(4.0, 7.0)], [ax, 0.8], [1.5, W / 2]]),
            speed=rng.uniform(0.9, 1.5),
            start_delay=rng.uniform(1.0, 4.0),
            avoid_radius=0.0,  # a loaded cart coming around the corner: no yielding
        )
    ]
    start = [1.0, W / 2, 0.0]
    goal = [12 - W / 2, 8.0]
    waypoints = [[12 - W / 2, W / 2], goal]  # corner center, then up the arm
    return _finish("blind_corner", segs, (0, 0, 12, 9), start, goal, agents, waypoints)


def make_warehouse(rng: np.random.Generator) -> Layout:
    """20m x 10m hall with shelf rows; a cart crosses the aisles."""
    L, W = 20.0, 10.0
    segs = rect(0, 0, L, W)
    # Two rows of shelves with a middle aisle; gaps between shelves let the cart cross.
    shelf_w, shelf_h = 3.0, 1.2
    for row_y in (2.2, W - 2.2 - shelf_h):
        x = 3.0
        while x + shelf_w < L - 3.0:
            if rng.random() < 0.85:
                segs += rect(x, row_y, shelf_w, shelf_h)
            x += shelf_w + rng.uniform(1.2, 2.0)
    # Cart crossing the middle aisle vertically through a gap (occluded by shelves).
    agents = []
    for _ in range(int(rng.integers(1, 3))):
        cx = rng.uniform(5.0, L - 5.0)
        agents.append(
            MovingAgent(
                np.array([[cx, 1.0], [cx, W - 1.0]]),
                speed=rng.uniform(0.5, 1.0),
                radius=0.4,
                start_delay=rng.uniform(0, 6),
                avoid_radius=0.0,  # carts never yield
            )
        )
    start = [1.2, W / 2, 0.0]
    goal = [L - 1.2, W / 2]
    return _finish("warehouse", segs, (0, 0, L, W), start, goal, agents)


LAYOUTS = {
    "corridor": make_corridor,
    "blind_corner": make_blind_corner,
    "warehouse": make_warehouse,
}


def make_layout(name: str, rng: np.random.Generator) -> Layout:
    if name == "random":
        name = list(LAYOUTS)[int(rng.integers(len(LAYOUTS)))]
    return LAYOUTS[name](rng)


# ---------------------------------------------------------------- geometry ---

def seg_point_dist(segs: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Distance from point p (2,) to each segment in segs (S, 4)."""
    a, b = segs[:, :2], segs[:, 2:]
    ab = b - a
    denom = np.maximum((ab * ab).sum(-1), 1e-12)
    t = np.clip(((p - a) * ab).sum(-1) / denom, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.linalg.norm(proj - p, axis=-1)


def raycast(
    origin: np.ndarray,
    angles: np.ndarray,
    segs: np.ndarray,
    circles: np.ndarray | None,
    max_range: float,
) -> np.ndarray:
    """Cast rays from origin at world-frame angles. Returns ranges (N,).

    circles: (C, 3) rows of (cx, cy, radius) or None.
    """
    n = len(angles)
    d = np.stack([np.cos(angles), np.sin(angles)], axis=-1)  # (N, 2)
    best = np.full(n, max_range)

    if len(segs):
        a = segs[:, :2]  # (S, 2)
        r = segs[:, 2:] - a  # (S, 2)
        ao = a[None, :, :] - origin[None, None, :]  # (1, S, 2)
        dxr = d[:, None, 0] * r[None, :, 1] - d[:, None, 1] * r[None, :, 0]  # (N, S)
        dxr = np.where(np.abs(dxr) < 1e-12, np.nan, dxr)
        t = (ao[..., 0] * r[None, :, 1] - ao[..., 1] * r[None, :, 0]) / dxr
        u = (ao[..., 0] * d[:, None, 1] - ao[..., 1] * d[:, None, 0]) / dxr
        valid = (t >= 0) & (u >= 0) & (u <= 1)
        t = np.where(valid, t, np.inf)
        best = np.minimum(best, np.nanmin(np.where(np.isnan(t), np.inf, t), axis=1))

    if circles is not None and len(circles):
        oc = circles[None, :, :2] - origin[None, None, :]  # (1, C, 2)
        b = (d[:, None, :] * oc).sum(-1)  # (N, C)
        cc = (oc * oc).sum(-1) - circles[None, :, 2] ** 2  # (1, C)
        disc = b * b - cc
        t = b - np.sqrt(np.maximum(disc, 0.0))
        valid = (disc >= 0) & (t >= 0)
        t = np.where(valid, t, np.inf)
        best = np.minimum(best, t.min(axis=1))

    return best


def line_of_sight(p: np.ndarray, q: np.ndarray, segs: np.ndarray) -> bool:
    """True if the segment p->q does not cross any wall."""
    v = q - p
    dist = float(np.linalg.norm(v))
    if dist < 1e-9:
        return True
    ang = np.array([np.arctan2(v[1], v[0])])
    hit = raycast(p, ang, segs, None, max_range=dist + 1.0)[0]
    return hit >= dist - 1e-6
