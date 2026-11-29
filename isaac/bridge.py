"""IsaacNavEnv — the one file that touches Isaac Sim APIs (Isaac Sim 4.5, pip).

Emits the SAME observation dict as drwm.envs.env.DynamicNavEnv so every
controller and metric runs verbatim. Scene is built procedurally (corridor
walls + boxes mirroring the 2D layout recipe) — no warehouse asset
dependency; the Carter robot USD is the only cloud asset. Real physics
supplies what the 2D sim hand-coded: rigid-body inertia, torque-limited
wheel drives (finite braking authority -> calibratable a_brake), raycast
lidar against 3D geometry.

Collision detection is analytic (known wall/mover geometry, same semantics
as the 2D env); dynamics and sensing are Isaac's.
"""
from __future__ import annotations

import numpy as np

N_BEAMS = 72
MAX_RANGE = 8.0
ROBOT_RADIUS = 0.4          # Carter chassis footprint (approx)
DT_CONTROL = 0.1
PHYSICS_HZ = 60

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

_app = None


def _boot(headless: bool = True):
    global _app
    if _app is None:
        from isaacsim import SimulationApp
        _app = SimulationApp({"headless": headless})
    return _app


class IsaacNavEnv:
    def __init__(self, op_cfg, seed: int = 0, headless: bool = True,
                 sensor: str = "lidar", est_vel: bool = False,
                 depth_noise: bool = False, fov_deg: float = 360.0,
                 governor: bool = False):
        """sensor: "lidar" (360°, LOS-gated true-id detections) or "depth"
        (87° forward camera; detections clustered from the image).
        est_vel: strip privileged mover velocity in lidar mode and estimate
        it by finite differences, as the depth path must — fair comparison.
        fov_deg: lidar-path field-of-view mask (scan outside ±fov/2 = max
        range, detections gated by bearing) — FOV as a pure observability
        variable (Experiment 3). governor: sensor-horizon speed cap applied
        in the env to whatever the controller commands (Rule A, both
        controllers): stopping distance ≤ 0.6 × forward free range.
        """
        _boot(headless)
        self.cfg = op_cfg
        self.sensor = sensor
        self.est_vel = est_vel or sensor == "depth"
        self.depth_noise = depth_noise
        self.fov_deg = float(fov_deg)
        self.governor = governor
        self._last_scan = np.full(N_BEAMS, MAX_RANGE, dtype=np.float32)
        self.rng = np.random.default_rng(seed)
        self._noise_rng = np.random.default_rng(seed + 7)
        self._build_world()

    # ------------------------------------------------------------ scene
    def _build_world(self):
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import FixedCuboid, VisualCuboid
        from isaacsim.robot.wheeled_robots.robots import WheeledRobot
        from isaacsim.robot.wheeled_robots.controllers import DifferentialController
        from isaacsim.storage.native import get_assets_root_path

        self.world = World(stage_units_in_meters=1.0,
                           physics_dt=1.0 / PHYSICS_HZ,
                           rendering_dt=1.0 / PHYSICS_HZ)
        self.world.scene.add_default_ground_plane()

        # Corridor 20 x 4 m, walls as fixed cuboids (h=1 m, t=0.1 m).
        self._wall_segs = []
        self._boxes = []
        L, W = 20.0, 4.0
        for (cx, cy, sx, sy) in [(L/2, -0.05, L, 0.1), (L/2, W+0.05, L, 0.1),
                                 (-0.05, W/2, 0.1, W), (L+0.05, W/2, 0.1, W)]:
            self._add_block(cx, cy, sx, sy)
        # 2-3 boxes on jittered slots, alternating sides (2D recipe).
        n_boxes = int(self.rng.integers(2, 4))
        xs = np.linspace(4.0, L - 5.0, n_boxes) + self.rng.uniform(-0.7, 0.7, n_boxes)
        for i, bx in enumerate(xs):
            bw, bh = self.rng.uniform(0.8, 1.4), self.rng.uniform(1.2, 2.0)
            by = bh / 2 if i % 2 == 0 else W - bh / 2
            self._add_block(bx + bw/2, by, bw, bh)

        # Carter robot.
        assets = get_assets_root_path()
        self.robot = self.world.scene.add(WheeledRobot(
            prim_path="/World/carter", name="carter",
            usd_path=assets + "/Isaac/Robots/Carter/carter_v1.usd",
            wheel_dof_names=["left_wheel", "right_wheel"],
            create_robot=True, position=np.array([1.0, W/2, 0.3])))
        self.diff = DifferentialController(name="diff", wheel_radius=0.24,
                                           wheel_base=0.54)

        # Movers: visual cuboids driven kinematically (non-yielding hazards).
        self.movers = []
        for i in range(self.cfg.n_hazards):
            # FixedCuboid: movers need COLLIDERS or the lidar cannot see
            # them (VisualCuboid made them invisible to every scan-based
            # controller — 9/10 deaths). Kinematic motion via set_world_pose.
            m = self.world.scene.add(FixedCuboid(
                prim_path=f"/World/mover{i}", name=f"mover{i}",
                position=np.array([8.0 + 4*i, W/2, 0.8]),
                scale=np.array([0.5, 0.5, 1.6]), color=np.array([0.7, 0.2, 0.2])))
            self.movers.append({"prim": m, "pos": None, "vel": None, "wp": None})

        self._make_lidar()
        if self.sensor == "depth":
            self._make_camera()
        self.world.reset()
        if self.sensor == "depth":
            self.cam.initialize()
            self._configure_camera()
            self.cam.add_distance_to_image_plane_to_frame()
            # Use the camera's ACTUAL intrinsics for unprojection — the
            # nominal 87° assumption displaced far FOV-edge points by up to
            # 0.9 m (phantom clusters along rays, id churn).
            self._cam_K = np.asarray(self.cam.get_intrinsics_matrix(), dtype=np.float64)
            from perception import IMG_W
            hfov = 2 * np.degrees(np.arctan(IMG_W / (2 * self._cam_K[0, 0])))
            print(f"depth camera intrinsics fx={self._cam_K[0,0]:.1f} fy={self._cam_K[1,1]:.1f} "
                  f"cx={self._cam_K[0,2]:.1f} cy={self._cam_K[1,2]:.1f} -> actual HFOV {hfov:.1f} deg",
                  flush=True)
        # Finite actuation authority -> real commitment distance.
        try:
            n_dof = self.robot.num_dof
            self.robot.get_articulation_controller().set_max_efforts(
                np.full(n_dof, float(getattr(self.cfg, "max_wheel_effort", 6.0))))
        except Exception as e:  # noqa: BLE001
            print("max_efforts not set:", e)

    def _add_block(self, cx, cy, sx, sy):
        from isaacsim.core.api.objects import FixedCuboid
        i = len(self._boxes)
        self._boxes.append(self.world.scene.add(FixedCuboid(
            prim_path=f"/World/block{i}", name=f"block{i}",
            position=np.array([cx, cy, 1.25]),
            scale=np.array([sx, sy, 2.5]))))
        x0, y0 = cx - sx/2, cy - sy/2
        x1, y1 = cx + sx/2, cy + sy/2
        self._wall_segs += [(x0, y0, x1, y0), (x1, y0, x1, y1),
                            (x1, y1, x0, y1), (x0, y1, x0, y0)]
        self._wall_segs_np = np.asarray(self._wall_segs, dtype=np.float64)

    def _make_lidar(self):
        # Isaac 4.5 moved the PhysX range sensor to isaacsim.sensors.physx.
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension("isaacsim.sensors.physx")
        import omni.kit.commands
        ok, self._lidar_prim = omni.kit.commands.execute(
            "RangeSensorCreateLidar",
            path="/World/carter/chassis_link/lidar",
            min_range=0.15, max_range=MAX_RANGE,
            draw_points=False, draw_lines=False,
            horizontal_fov=360.0, vertical_fov=1.0,
            horizontal_resolution=360.0 / N_BEAMS, vertical_resolution=1.0,
            rotation_rate=0.0, high_lod=False,
            yaw_offset=0.0, enable_semantics=False)
        # Lift the sensor above the chassis mesh: at the link origin every
        # beam self-hits the robot's own collision geometry at ~0.2 m.
        import omni.usd
        from pxr import UsdGeom, Gf
        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath("/World/carter/chassis_link/lidar")
        UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.75))
        try:
            from isaacsim.sensors.physx import _range_sensor
        except ImportError:  # older namespace
            from omni.isaac.range_sensor import _range_sensor
        self._lidar_if = _range_sensor.acquire_lidar_sensor_interface()
        self._lidar_path = "/World/carter/chassis_link/lidar"

    def _make_camera(self):
        """Forward depth camera on the chassis: RealSense-D435-class spec
        (87° HFOV via focal/aperture, 160x120, 0.3-10 m clip)."""
        from isaacsim.sensors.camera import Camera
        from perception import IMG_W, IMG_H, HFOV_DEG, CAM_HEIGHT, CAM_FWD
        self.cam = Camera(prim_path="/World/carter/chassis_link/depth_cam",
                          name="depth_cam", resolution=(IMG_W, IMG_H),
                          translation=np.array([CAM_FWD, 0.0, CAM_HEIGHT]))
        # focal/aperture/clip need the render product, which only exists
        # after initialize() -> set in _configure_camera().

    def _configure_camera(self):
        from perception import HFOV_DEG
        aperture = 20.955
        self.cam.set_horizontal_aperture(aperture)
        self.cam.set_focal_length(aperture / (2 * np.tan(np.deg2rad(HFOV_DEG) / 2)))
        self.cam.set_clipping_range(0.3, 10.0)

    # ------------------------------------------------------------ lifecycle
    def reset(self, seed: int | None = None) -> dict:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.world.reset()
        # world.reset() restores USD default drive limits — re-cap efforts
        # every episode or braking authority silently becomes unlimited.
        try:
            self.robot.get_articulation_controller().set_max_efforts(
                np.full(self.robot.num_dof,
                        float(getattr(self.cfg, "max_wheel_effort", 8.0))))
        except Exception as e:  # noqa: BLE001
            print("max_efforts (reset) not set:", e)
        W = 4.0
        self.robot.set_world_pose(position=np.array([1.0, W/2, 0.3]),
                                  orientation=np.array([1.0, 0, 0, 0]))
        for i, m in enumerate(self.movers):
            # Oncoming/crossing movers at cfg.hazard_speed (2D recipe).
            x0 = float(self.rng.uniform(9.0, 18.0))
            y = float(self.rng.uniform(0.8, W - 0.8))
            m["pos"] = np.array([x0, y])
            m["wp"] = np.array([2.0, float(self.rng.uniform(0.8, W - 0.8))])
            m["wp_back"] = np.array([float(self.rng.uniform(14.0, 18.0)),
                                     float(self.rng.uniform(0.8, W - 0.8))])
            m["vel"] = np.zeros(2)
            m["delay"] = float(self.rng.uniform(0.0, 3.0))
            m["prim"].set_world_pose(position=np.array([x0, y, 0.8]))
        self.t = 0.0
        self._v_exec = 0.0
        self._goal = np.asarray(self.cfg.goal, dtype=np.float64)
        from perception_assoc import DetectionAssociator
        self._assoc = DetectionAssociator(dt=DT_CONTROL)
        for _ in range(int(PHYSICS_HZ * 0.2)):  # settle
            self.world.step(render=False)
        self.world.render()
        if self.sensor == "depth":
            # camera annotators lag the first frames after reset
            for _ in range(5):
                self.world.render()
                f = self.cam.get_current_frame().get("distance_to_image_plane")
                if f is not None and np.asarray(f).size > 0:
                    break
        return self._observe()

    def step(self, action: int):
        name, v, w = ACTIONS[action]
        v *= self.cfg.speed_cap
        if self.governor and v > 0:
            # Rule A: never outrun the sensor horizon. Forward free range =
            # min scan within ±30° (6 bins of 5°); cap v so that
            # v*tau + v^2/(2a) <= 0.6 * d_vis, tau = 0.25 s reaction.
            c = N_BEAMS // 2
            d_vis = float(self._last_scan[c - 6:c + 7].min())
            a_b, tau = float(self.cfg.brake_limit), 0.25
            v_safe = max(0.0, -tau * a_b + np.sqrt((tau * a_b) ** 2 + 2 * a_b * 0.6 * d_vis))
            v = min(v, v_safe)
        n_sub = int(DT_CONTROL * PHYSICS_HZ)
        collision = False
        dt_p = 1.0 / PHYSICS_HZ
        for _ in range(n_sub):
            # Motor-controller command ramp: the physical source of
            # commitment distance (real drives do exactly this).
            if v > self._v_exec:
                self._v_exec = min(self._v_exec + self.cfg.accel_limit * dt_p, v)
            else:
                self._v_exec = max(self._v_exec - self.cfg.brake_limit * dt_p, v)
            self.robot.apply_wheel_actions(self.diff.forward([self._v_exec, w]))
            self._step_movers(1.0 / PHYSICS_HZ)
            self.world.step(render=False)
            self.t += 1.0 / PHYSICS_HZ
            if self._check_collision():
                collision = True
                break
        # PhysX lidar refreshes on the kit update loop, which pure physics
        # stepping skips — one render per CONTROL step keeps the scan live.
        self.world.render()
        obs = self._observe()
        d = self._goal_dist()
        success = d < 0.6
        timeout = self.t >= self.cfg.max_time
        done = collision or success or timeout
        info = {"collision": collision, "success": success,
                "timeout": timeout and not success and not collision,
                "goal_dist": d, "time": self.t, "battery": 1.0}
        return obs, 0.0, done, info

    # ------------------------------------------------------------ internals
    def _step_movers(self, dt):
        # 2D-pedestrian semantics: waypoint ping-pong + curve AROUND the
        # robot (repulsion blend). Non-yielding swarms in a 4 m corridor
        # kill every controller — OP1 must be genuinely benign.
        robot = self._pose2d()[:2]
        for m in self.movers:
            if self.t < m["delay"]:
                m["vel"] = np.zeros(2)
                continue
            to = m["wp"] - m["pos"]
            dist = float(np.linalg.norm(to))
            if dist < 0.15:
                m["wp"], m["wp_back"] = m["wp_back"], m["wp"]
                continue
            desired = to / dist * self.cfg.hazard_speed
            away = m["pos"] - robot
            d_r = float(np.linalg.norm(away))
            zone = 1.15
            if 1e-6 < d_r < zone:
                desired = desired + away / d_r * self.cfg.hazard_speed                           * (zone - d_r) / zone * 2.0
                n = float(np.linalg.norm(desired))
                if n > self.cfg.hazard_speed:
                    desired = desired / n * self.cfg.hazard_speed
            m["vel"] = desired
            m["pos"] = m["pos"] + desired * dt
            m["prim"].set_world_pose(position=np.array([*m["pos"], 0.8]))

    def _pose2d(self):
        p, q = self.robot.get_world_pose()
        # yaw from quaternion (w,x,y,z)
        yaw = np.arctan2(2*(q[0]*q[3] + q[1]*q[2]), 1 - 2*(q[2]**2 + q[3]**2))
        return np.array([p[0], p[1], yaw])

    def _observe(self) -> dict:
        pose = self._pose2d()
        lin, ang = self.robot.get_linear_velocity(), self.robot.get_angular_velocity()
        v_fwd = float(lin[0]*np.cos(pose[2]) + lin[1]*np.sin(pose[2]))

        if self.sensor == "depth":
            scan, detections = self._observe_depth(pose)
        else:
            depth = self._lidar_if.get_linear_depth_data(self._lidar_path)
            scan = np.asarray(depth, dtype=np.float32).reshape(-1)[:N_BEAMS]
            if scan.size < N_BEAMS:
                scan = np.full(N_BEAMS, MAX_RANGE, dtype=np.float32)
            scan = np.clip(np.nan_to_num(scan, nan=MAX_RANGE), 0, MAX_RANGE)
            half = np.deg2rad(self.fov_deg) / 2.0
            if self.fov_deg < 360.0:
                bearing = np.linspace(-np.pi, np.pi, N_BEAMS, endpoint=False)
                scan = np.where(np.abs(bearing) <= half, scan, MAX_RANGE).astype(np.float32)
            detections = []
            for i, m in enumerate(self.movers):
                rel = m["pos"] - pose[:2]
                dist = float(np.linalg.norm(rel))
                if dist > self.cfg.detect_range or not self._los(pose[:2], m["pos"]):
                    continue
                if self.fov_deg < 360.0:
                    b = np.arctan2(rel[1], rel[0]) - pose[2]
                    b = (b + np.pi) % (2 * np.pi) - np.pi
                    if abs(b) > half:
                        continue
                det = {"id": i, "pos": m["pos"].copy(), "radius": 0.35}
                if not self.est_vel:
                    det["vel"] = m["vel"].copy()      # privileged (legacy)
                detections.append(det)
            if self.est_vel:
                detections = self._assoc.step(detections)
        self._last_scan = scan
        return {"scan": scan, "beam_dropped": np.zeros(N_BEAMS, bool),
                "pose": pose.astype(np.float32),
                "vel": np.array([v_fwd, float(ang[2])], dtype=np.float32),
                "goal": self._goal.astype(np.float32),
                "detections": detections, "battery": 1.0,
                "time_frac": self.t / self.cfg.max_time, "clean": False}

    def _observe_depth(self, pose):
        """Depth image -> pseudo-scan + id/velocity-estimated detections.
        Camera-frame clusters are rotated into the world frame for the
        tracker (which stores world positions, like the lidar path)."""
        from perception import (depth_to_points, points_to_scan,
                                cluster_detections, add_depth_noise)
        frame = self.cam.get_current_frame()
        img = frame.get("distance_to_image_plane")
        if img is None or np.asarray(img).size == 0:
            scan = np.full(N_BEAMS, MAX_RANGE, dtype=np.float32)
            return scan, self._assoc.step([])
        img = np.asarray(img, dtype=np.float64)
        if self.depth_noise:
            img = add_depth_noise(img, self._noise_rng)
        pts = depth_to_points(img, MAX_RANGE, K=getattr(self, "_cam_K", None))
        scan = points_to_scan(pts, N_BEAMS, MAX_RANGE)
        # Mapped environment: static geometry (walls, boxes) comes from an
        # analytic raycast against the known map — the lidar column senses
        # the same geometry physically. Dynamic hazards remain observable
        # ONLY through the forward depth camera (design amendment, see
        # PAPER_EVIDENCE: isolates hazard observability as the variable).
        from drwm.envs.world import raycast
        beam = np.linspace(-np.pi, np.pi, N_BEAMS, endpoint=False) + pose[2]
        static = raycast(pose[:2], beam, self._wall_segs_np, None, MAX_RANGE)
        scan = np.minimum(scan, np.asarray(static, dtype=np.float32))
        c, s = np.cos(pose[2]), np.sin(pose[2])
        from drwm.envs.world import seg_point_dist
        dets = []
        for p in cluster_detections(pts, MAX_RANGE):
            wx = pose[0] + c * p[0] - s * p[1]
            wy = pose[1] + s * p[0] + c * p[1]
            w = np.array([wx, wy])
            # Static-map filtering: clusters lying on known walls/boxes are
            # map, not hazards (a visible box face clusters as a phantom
            # mover and froze the MPC in diagnostics). Mover centroids sit
            # >= ~0.5 m off any static face; surface fragments sit ~0.1-0.3.
            if seg_point_dist(self._wall_segs_np, w).min() < 0.5:
                continue
            dets.append({"pos": w, "radius": 0.35})
        return scan, self._assoc.step(dets)

    def _los(self, p, q) -> bool:
        from drwm.envs.world import raycast
        v = q - p
        d = float(np.linalg.norm(v))
        if d < 1e-9:
            return True
        ang = np.array([np.arctan2(v[1], v[0])])
        return raycast(p, ang, self._wall_segs_np, None, d + 1.0)[0] >= d - 1e-6

    def _check_collision(self) -> bool:
        from drwm.envs.world import seg_point_dist
        pose = self._pose2d()
        if seg_point_dist(self._wall_segs_np, pose[:2]).min() < ROBOT_RADIUS:
            return True
        for m in self.movers:
            if np.linalg.norm(m["pos"] - pose[:2]) < ROBOT_RADIUS + 0.35:
                return True
        return False

    def _goal_dist(self) -> float:
        return float(np.linalg.norm(self._goal - self._pose2d()[:2]))
