"""Dynamic navigation environment with explicit sensing and compute costs.

The robot is a unicycle with a 2D lidar. Observation is imperfect: beams are
noisy and can drop out, and moving agents are reported only when in line of
sight. The REOBSERVE action buys a clean, dropout-free scan at the cost of
3 timesteps of standing still plus extra battery — sensing is never free.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .world import Layout, make_layout, raycast, seg_point_dist

# Discrete action set: (linear velocity m/s, angular velocity rad/s).
# Rotate-in-place matters: without it a robot parked near an obstacle face has
# no feasible escape arc (min turning radius v/w ~ 0.9 m) and deadlocks.
ACTIONS = {
    0: ("forward", 1.0, 0.0),
    1: ("forward_left", 0.8, 0.9),
    2: ("forward_right", 0.8, -0.9),
    3: ("slow", 0.3, 0.0),
    4: ("stop", 0.0, 0.0),
    5: ("rotate_left", 0.0, 1.2),
    6: ("rotate_right", 0.0, -1.2),
    7: ("reobserve", 0.0, 0.0),
}
N_ACTIONS = len(ACTIONS)
REOBSERVE = 7


@dataclass
class EnvConfig:
    layout: str = "random"
    dt: float = 0.1
    max_time: float = 60.0
    robot_radius: float = 0.3
    # --- inertia (the necessary physics fix): actions command a TARGET
    # velocity; actual velocity integrates toward it under accel/brake
    # limits, so stopping distance is v^2/(2*brake) + v*delay instead of
    # zero. Without this, see-then-stop feedback needs no foresight and
    # prediction has no ecological niche. accel=None restores the legacy
    # kinematic (instant-stop) world used as a boundary condition.
    accel: float | None = 1.0   # m/s^2 toward higher speed
    brake: float = 1.2          # m/s^2 toward lower speed
    speed_scale: float = 1.0    # multiplies every action's linear velocity
                                # (the v knob of commitment distance
                                #  d_commit = v*tau + v^2/(2*brake))
    agent_speed_scale: float = 1.0  # multiplies all moving-agent speeds:
                                # the hazard/robot speed-ratio axis of the
                                # foresight-gain characterization (Q1v2)
    # --- dynamics mismatch (all default OFF -> nominal dynamics) ---
    # The point is model mismatch, not a harder task: MPC keeps planning with
    # the nominal unicycle model, while a learned WM sees the true transition
    # statistics in its training data.
    actuation_delay: int = 0       # commands take effect this many steps late
    drag_range: tuple = (1.0, 1.0)  # per-episode velocity multiplier (hidden ground)
    slip_std: float = 0.0          # per-step multiplicative noise on v and w
    n_beams: int = 72
    max_range: float = 8.0
    scan_noise: float = 0.05       # std in meters (normal step)
    scan_dropout: float = 0.10     # per-beam dropout prob (normal step)
    odom_noise: float = 0.01
    agent_pos_noise: float = 0.10  # noise on detected agent positions
    reobserve_substeps: int = 3    # world keeps moving while you look carefully
    # Dual-mode sensing (L4): the default low-power mode detects moving
    # agents only within this range; REOBSERVE buys one full-range clean
    # scan. Walls/scan geometry are unaffected (they are static and cheap).
    agent_detect_range: float | None = None  # None -> full max_range
    goal_radius: float = 0.5
    battery_init: float = 1.0
    battery_move: float = 0.0004   # per step at full speed
    battery_idle: float = 0.0001
    battery_sense: float = 0.0006  # extra for reobserve


def make_level_cfg(level: str, **overrides) -> EnvConfig:
    """Layered experiment protocol. Each layer isolates one mechanism:
      L0 legacy kinematic world (boundary condition: prediction unneeded)
      L1 inertia only          (does foresight gain value at all?)
      L2 + actuation delay     (staleness)
      L3 + drag/slip mismatch  (learned WM vs nominal-model MPC)
      L4 + sensing degradation (reobserve/slow/stop)
    """
    presets = {
        "L0": dict(accel=None),
        "L1": dict(accel=1.0, brake=1.2),
        "L2": dict(accel=1.0, brake=1.2, actuation_delay=1),
        "L3": dict(accel=1.0, brake=1.2, actuation_delay=1,
                   drag_range=(0.85, 1.1), slip_std=0.08),
        # L4 centers OCCLUSION (feedback unavailability), not sensor spam:
        # L3 physics + moderate degradation; the sensing-cost knob is
        # reobserve_substeps (swept separately in l4_sensing_sweep).
        "L4": dict(accel=1.0, brake=1.2, actuation_delay=1,
                   drag_range=(0.85, 1.1), slip_std=0.08,
                   scan_dropout=0.15, agent_pos_noise=0.15,
                   # calibrated: at 2.0 m the stale-vs-oracle gap opens to
                   # +0.15 (0.85 vs 1.00) — sensing policy has a niche
                   agent_detect_range=2.0),
    }
    return EnvConfig(**{**presets[level], **overrides})


class DynamicNavEnv:
    """Not gym-registered on purpose; the API is reset()/step() with dict obs."""

    def __init__(self, cfg: EnvConfig | None = None, seed: int | None = None):
        self.cfg = cfg or EnvConfig()
        self.rng = np.random.default_rng(seed)
        self.layout: Layout | None = None

    # ------------------------------------------------------------- lifecycle
    def reset(self, seed: int | None = None) -> dict:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.layout = make_layout(self.cfg.layout, self.rng)
        if self.cfg.agent_speed_scale != 1.0:
            for ag in self.layout.agents:
                ag.speed *= self.cfg.agent_speed_scale
        self.pose = self.layout.start_pose.copy()  # x, y, theta
        self.vel = np.zeros(2)  # v, w actually applied last step
        self.t = 0.0
        self.battery = self.cfg.battery_init
        self.steps = 0
        self._wp_idx = 0
        self.v_cur = 0.0
        self._drag = float(self.rng.uniform(*self.cfg.drag_range))
        self._cmd_queue = [(0.0, 0.0)] * self.cfg.actuation_delay
        self._prev_goal_dist = self._goal_dist()
        return self._observe(clean=False)

    def step(self, action: int) -> tuple[dict, float, bool, dict]:
        cfg = self.cfg
        name, v_cmd, w_cmd = ACTIONS[action]
        v_cmd *= cfg.speed_scale
        substeps = cfg.reobserve_substeps if action == REOBSERVE else 1

        # Actuation delay: the command that takes effect now was issued
        # `actuation_delay` steps ago; today's command joins the queue.
        if cfg.actuation_delay > 0:
            self._cmd_queue.append((v_cmd, w_cmd))
            v_eff, w_eff = self._cmd_queue.pop(0)
        else:
            v_eff, w_eff = v_cmd, w_cmd

        collision = False
        for _ in range(substeps):
            # Inertia: integrate actual velocity toward the (possibly delayed)
            # commanded target under accel/brake limits.
            if cfg.accel is not None:
                if v_eff > self.v_cur:
                    self.v_cur = min(self.v_cur + cfg.accel * cfg.dt, v_eff)
                else:
                    self.v_cur = max(self.v_cur - cfg.brake * cfg.dt, v_eff)
            else:
                self.v_cur = v_eff
            v_k, w_k = self.v_cur * self._drag, w_eff
            if cfg.slip_std > 0:
                v_k *= max(0.0, 1.0 + self.rng.normal(0, cfg.slip_std))
                w_k *= 1.0 + self.rng.normal(0, cfg.slip_std)
            # Robot kinematics (agents move even while the robot reobserves).
            self.pose[2] += w_k * cfg.dt
            self.pose[0] += v_k * np.cos(self.pose[2]) * cfg.dt
            self.pose[1] += v_k * np.sin(self.pose[2]) * cfg.dt
            for ag in self.layout.agents:
                ag.step(cfg.dt, robot_pos=self.pose[:2])
            self.t += cfg.dt
            if self._in_collision():
                collision = True
                break
        # Odometry reports ACTUAL linear velocity (measurable), commanded w.
        self.vel = np.array([self.v_cur, w_cmd])
        self.steps += 1

        drain = cfg.battery_idle + cfg.battery_move * abs(v_cmd) * substeps
        if action == REOBSERVE:
            drain += cfg.battery_sense * substeps
        self.battery = max(0.0, self.battery - drain)

        # Advance waypoint guidance (last waypoint is the goal itself).
        wps = self.layout.waypoints
        while (self._wp_idx < len(wps) - 1
               and np.linalg.norm(wps[self._wp_idx] - self.pose[:2]) < 1.0):
            self._wp_idx += 1

        d = self._goal_dist()
        progress = self._prev_goal_dist - d
        self._prev_goal_dist = d
        success = float(np.linalg.norm(self.layout.goal - self.pose[:2])) < cfg.goal_radius
        timeout = self.t >= cfg.max_time
        done = collision or success or timeout

        reward = 2.0 * progress - 0.01 * substeps
        if action == REOBSERVE:
            reward -= 0.05
        if collision:
            reward -= 5.0
        if success:
            reward += 5.0

        obs = self._observe(clean=(action == REOBSERVE))
        info = {
            "collision": collision,
            "success": success,
            "timeout": timeout and not success and not collision,
            "goal_dist": d,
            "time": self.t,
            "battery": self.battery,
        }
        return obs, reward, done, info

    # ----------------------------------------------------------- observation
    def _observe(self, clean: bool) -> dict:
        cfg = self.cfg
        noise = 0.0 if clean else cfg.scan_noise
        dropout = 0.0 if clean else cfg.scan_dropout

        circles = np.array(
            [[a.pos[0], a.pos[1], a.radius] for a in self.layout.agents], dtype=np.float64
        ) if self.layout.agents else None
        beam_angles = self.pose[2] + np.linspace(-np.pi, np.pi, cfg.n_beams, endpoint=False)
        ranges = raycast(self.pose[:2], beam_angles, self.layout.walls, circles, cfg.max_range)
        ranges = ranges + self.rng.normal(0, noise, size=ranges.shape)
        dropped = self.rng.random(cfg.n_beams) < dropout
        ranges = np.where(dropped, cfg.max_range, np.clip(ranges, 0.0, cfg.max_range))

        # Agent detections: only if within range and unoccluded by walls.
        # In low-power mode (agent_detect_range set), moving agents are only
        # detected close by; a REOBSERVE (clean=True) restores full range.
        detect_range = cfg.max_range
        if cfg.agent_detect_range is not None and not clean:
            detect_range = cfg.agent_detect_range
        detections = []
        for i, ag in enumerate(self.layout.agents):
            rel = ag.pos - self.pose[:2]
            dist = float(np.linalg.norm(rel))
            if dist > detect_range:
                continue
            ang = np.array([np.arctan2(rel[1], rel[0])])
            wall_hit = raycast(self.pose[:2], ang, self.layout.walls, None, cfg.max_range)[0]
            if wall_hit < dist - ag.radius:
                continue  # occluded
            pn = 0.0 if clean else cfg.agent_pos_noise
            detections.append({
                "id": i,
                "pos": ag.pos + self.rng.normal(0, pn, 2),
                "vel": ag.vel + self.rng.normal(0, pn, 2),
                "radius": ag.radius,
            })

        odom_pose = self.pose + self.rng.normal(0, cfg.odom_noise, 3)
        return {
            "scan": ranges.astype(np.float32),
            "beam_dropped": dropped,
            "pose": odom_pose.astype(np.float32),
            "vel": self.vel.astype(np.float32),
            # Guidance target: current waypoint (== goal on the last leg).
            "goal": self.layout.waypoints[self._wp_idx].astype(np.float32),
            "detections": detections,
            "battery": float(self.battery),
            "time_frac": float(self.t / cfg.max_time),
            "clean": clean,
        }

    # -------------------------------------------------------------- helpers
    def _goal_dist(self) -> float:
        """Path distance to the goal through the remaining waypoints."""
        wps = self.layout.waypoints[self._wp_idx:]
        d = float(np.linalg.norm(wps[0] - self.pose[:2]))
        for i in range(len(wps) - 1):
            d += float(np.linalg.norm(wps[i + 1] - wps[i]))
        return d

    def _in_collision(self) -> bool:
        r = self.cfg.robot_radius
        if seg_point_dist(self.layout.walls, self.pose[:2]).min() < r:
            return True
        for ag in self.layout.agents:
            if np.linalg.norm(ag.pos - self.pose[:2]) < r + ag.radius:
                return True
        return False
