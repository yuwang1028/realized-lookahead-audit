"""Non-learned baselines. The reactive controller must FAIL on blind corners
and fast crossers for the world-model story to hold — verify that in eval,
don't assume it."""
from __future__ import annotations

import numpy as np

from .envs.env import REOBSERVE


class ReactiveController:
    """Corridor-clearance reactive policy on the raw scan (VFH-lite): for a
    candidate heading, free distance is how far the robot's full width can
    travel before hitting a scan return. Steers toward the goal through the
    freest heading. No prediction of obstacle motion whatsoever."""

    def __init__(
        self,
        robot_radius: float = 0.3,
        margin: float = 0.12,
        stop_dist: float = 0.65,
        slow_dist: float = 1.3,
        max_range: float = 8.0,
        brake: float = 1.2,
        react_time: float = 0.15,
    ):
        self.width = robot_radius + margin
        self.stop_dist = stop_dist
        self.slow_dist = slow_dist
        self.max_range = max_range
        self.brake = brake
        self.react_time = react_time
        self._rot_dir = None  # committed escape-rotation direction

    def _clearance(self, scan: np.ndarray, phi: float) -> float:
        """Free travel distance along heading phi for a robot of our width."""
        n = len(scan)
        angles = np.linspace(-np.pi, np.pi, n, endpoint=False)
        rel = angles - phi
        lat = scan * np.sin(rel)
        lon = scan * np.cos(rel)
        blocking = (np.abs(lat) < self.width) & (lon > 0) & (scan < self.max_range - 0.05)
        if not blocking.any():
            return self.max_range
        return float(lon[blocking].min())

    def act(self, state: dict, obs: dict | None = None) -> int:
        if obs is None:
            return 3
        scan = obs["scan"]
        vec = state["vec"]
        goal_ang = float(np.arctan2(vec[1], vec[2]))  # bearing in robot frame

        # Under inertia the robot cannot stop instantly: thresholds grow by
        # the physical stopping distance v^2/(2*brake) + v*reaction.
        v = float(obs["vel"][0]) if "vel" in obs else 0.0
        d_stop = v * v / (2 * self.brake) + v * self.react_time
        stop_dist = self.stop_dist + d_stop
        slow_dist = self.slow_dist + d_stop

        # Candidate headings roughly matching the arcs of the discrete actions.
        cands = {0: 0.0, 1: 0.45, 2: -0.45}
        clear = {a: self._clearance(scan, phi) for a, phi in cands.items()}
        score = {
            a: min(clear[a], 3.0) - 1.5 * abs(cands[a] - goal_ang) for a in cands
        }
        best = max(score, key=score.get)

        if clear[best] < stop_dist:
            # Nowhere safe ahead: rotate in place to search for an opening —
            # with COMMITTED direction. Re-choosing by goal side each step
            # flip-flops around the goal bearing (rotate-left/right limit
            # cycle at an obstacle face, deterministic under slow turning
            # dynamics); commit until the front actually clears.
            if self._rot_dir is None:
                self._rot_dir = 5 if goal_ang > 0 else 6
            return self._rot_dir
        self._rot_dir = None
        if best == 0:
            if clear[0] < slow_dist:
                return 3
            return 0
        return best


class UncertaintyThresholdController:
    """Non-learned adaptive-sensing baseline: reobserve whenever the
    observation-quality scalar (tracker uncertainty + dropout) exceeds a
    threshold; otherwise defer to the inner controller."""

    def __init__(self, inner, threshold: float = 0.25):
        self.inner = inner
        self.threshold = threshold

    def act(self, state: dict, obs: dict | None = None) -> int:
        if float(state["vec"][7]) > self.threshold:
            return REOBSERVE
        try:
            return self.inner.act(state, obs)
        except TypeError:
            return self.inner.act(state)


class OracleSensingController:
    """Upper-bound sensing policy with privileged access: reobserve exactly
    when a moving agent within `radius` of the robot is currently occluded
    and closing. Everything else defers to the inner controller. Requires
    run_episodes to attach the env each episode."""

    def __init__(self, inner, radius: float = 4.0):
        self.inner = inner
        self.radius = radius
        self._env = None

    def attach_env(self, env) -> None:
        self._env = env

    def act(self, state: dict, obs: dict | None = None) -> int:
        if self._env is not None and obs is not None:
            detected = {d["id"] for d in obs["detections"]}
            pos = self._env.pose[:2]
            for i, ag in enumerate(self._env.layout.agents):
                rel = ag.pos - pos
                dist = float(np.linalg.norm(rel))
                closing = float(rel @ ag.vel) < -0.05
                if i not in detected and dist < self.radius and closing:
                    return REOBSERVE
        try:
            return self.inner.act(state, obs)
        except TypeError:
            return self.inner.act(state)


class FixedReobserveController:
    """Wraps any controller; forces a reobserve every `period` decisions.
    The non-adaptive sensing baseline."""

    def __init__(self, inner, period: int = 10):
        self.inner = inner
        self.period = period
        self._i = 0

    def act(self, state: dict, obs: dict | None = None) -> int:
        self._i += 1
        if self._i % self.period == 0:
            return REOBSERVE
        try:
            return self.inner.act(state, obs)
        except TypeError:
            return self.inner.act(state)
