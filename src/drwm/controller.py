"""Rollout-scoring controller over the world model, plus the act/reobserve/
slow/stop fallback: if no candidate clears the value threshold, do not force
an action — buy information or reduce speed instead.

    V(s, a) = ΔG_hat  -  λ_r · Risk  -  λ_u · U  -  λ_c · C(a)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
try:
    import torch
except Exception:  # noqa: BLE001 — ImportError, or a broken system torch failing inside its own __init__
    # Edge deployment (Jetson without a working torch): the numpy parts of
    # this module — ACTION_COST, candidate_sequences, GeometricScorer,
    # MPCController and its subclasses — must still import. Only the
    # learned-world-model controllers need torch, and only inside methods.
    torch = None


def _no_grad(fn):
    """torch.no_grad() as a decorator when torch is present, identity otherwise."""
    return torch.no_grad()(fn) if torch is not None else fn

from .envs.env import ACTIONS, N_ACTIONS, REOBSERVE
from .state import VEC_DIM, K_TRACKS, TRACK_DIM, GRID_SIZE, GRID_EXTENT


@dataclass
class ControllerConfig:
    horizon: int = 10          # rollout steps (1s at 10 Hz)
    lambda_risk: float = 4.0
    lambda_unc: float = 0.5
    lambda_cost: float = 0.3
    tau: float = -0.5          # act only if best V exceeds this
    reobserve_cost: float = 0.30  # scaled with the env's sensing cost in L4
    # Motion-only incumbency bonus (anti-chatter). Under ramped actuation,
    # per-step re-decision flip-flops exactly as it did for MPC in Isaac
    # (fixed there with +0.08); the WM controller needs the SAME treatment
    # for instrument parity. Default 0.0 preserves all 2D results.
    incumbency: float = 0.0
    # Decision-relevance head gain: when the WM predicts "must change action
    # now" (intervene head), penalize non-turning first actions by this much.
    # 0.0 leaves the head unused (default, preserves all prior behavior).
    intervene_gain: float = 0.0
    # When > 0, blend the decision-value head into scoring: act increasingly
    # on argmax_a Q(s,a) rather than risk-penalized rollout progress. 1.0 =
    # pure Q-greedy over primitives (the follow-up method's deployment mode).
    q_gain: float = 0.0
    # Benchmark-only: force the rollout to also run the reconstruction/aux
    # decode heads. Decisions are unchanged (only risk/progress are consumed),
    # so this exists solely to measure the latency the decode heads would add
    # if NOT dropped at deployment (the "deploy selectively" cost on edge).
    bench_decode: bool = False
    device: str = "cpu"


# Per-action compute/energy cost C(a): moving is cheap-ish, reobserve is dear.
ACTION_COST = np.array([0.0, 0.02, 0.02, 0.05, 0.10, 0.08, 0.08, 0.30])


def candidate_sequences(horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Two-phase candidates (a1 for H/2 steps, then a2): single held primitives
    cannot express 'turn, then go' and get stuck at obstacle faces. Returns
    (C, H) int array and per-candidate mean action cost (C,)."""
    prims = [0, 1, 2, 3, 4, 5, 6]
    half = horizon // 2
    seqs = [[a1] * half + [a2] * (horizon - half) for a1 in prims for a2 in prims]
    seqs.append([REOBSERVE] * horizon)
    seqs = np.asarray(seqs, dtype=np.int64)
    return seqs, ACTION_COST[seqs].mean(axis=1)


class WMController:
    """Accepts a single world model or a list (deep ensemble). With a list,
    risk/progress/uncertainty are averaged across members — closed-loop
    quality is dominated by counterfactual queries the training distribution
    underdetermines, and ensembling directly attacks that variance."""

    def __init__(self, model, cfg: ControllerConfig | None = None):
        models = model if isinstance(model, (list, tuple)) else [model]
        self.models = [m.eval() for m in models]
        self.cfg = cfg or ControllerConfig()
        seqs, _ = candidate_sequences(self.cfg.horizon)
        self._seqs = torch.as_tensor(seqs, device=self.cfg.device)
        ac = ACTION_COST.copy()
        ac[REOBSERVE] = self.cfg.reobserve_cost
        self._costs = ac[seqs].mean(axis=1)
        self._first = np.asarray(seqs[:, 0])
        self._last_action = None

    @_no_grad
    def act(self, state: dict) -> int:
        cfg = self.cfg
        vec = torch.as_tensor(state["vec"], device=cfg.device).unsqueeze(0)
        grid = torch.as_tensor(state["grid"], device=cfg.device).unsqueeze(0)
        n_cand = len(self._seqs)

        risks, progs, uncs = [], [], []
        for m in self.models:
            h0 = m.encode(vec, grid)
            out = m.rollout(h0.repeat(n_cand, 1), self._seqs, decode=cfg.bench_decode)
            risks.append(torch.sigmoid(out["risk"]).max(dim=1).values)  # worst-case
            progs.append(out["prog_mu"][:, -1])                         # at horizon end
            uncs.append(out["prog_logvar"].exp().sqrt().mean(dim=1))
        risk = torch.stack(risks).mean(0)
        prog = torch.stack(progs).mean(0)
        unc = torch.stack(uncs).mean(0)
        if len(self.models) > 1:  # disagreement is uncertainty too
            unc = unc + torch.stack(progs).std(0)

        v = (
            prog.cpu().numpy()
            - cfg.lambda_risk * risk.cpu().numpy()
            - cfg.lambda_unc * unc.cpu().numpy()
            - cfg.lambda_cost * self._costs
        )
        if cfg.incumbency > 0 and self._last_action is not None:
            v = v + cfg.incumbency * ((self._first == self._last_action)
                                      & (self._first != 4))
        if cfg.intervene_gain > 0:
            # "Must change action now": average the intervene heads; when it
            # fires, penalize straight/slow/stop first actions so a committed
            # evasive turn wins before the state looks dangerous.
            p_int = float(torch.stack(
                [torch.sigmoid(m.intervene(m.encode(vec, grid))) for m in self.models]
            ).mean())
            straight = np.isin(self._first, (0, 3, 4))
            v = v - cfg.intervene_gain * p_int * straight
        if cfg.q_gain > 0:
            # Decision-value head: add the ensemble Q of each candidate's first
            # action. Large gain -> argmax-Q greedy over primitives.
            Q = torch.stack([m.q_values(m.encode(vec, grid))[:, :7] for m in self.models]
                            ).mean(0).squeeze(0).cpu().numpy()
            fa = np.where(self._first < 7, self._first, 0)   # reobserve->0, masked next
            qcand = Q[fa] * (self._first < 7)
            v = v + cfg.q_gain * qcand
        best = int(np.argmax(v))
        self._last_action = int(self._seqs[best, 0]) if v[best] >= cfg.tau else None
        if v[best] < cfg.tau:
            # No candidate is good enough. If observation quality is the
            # problem, buy information; otherwise ESCAPE along the least-risky
            # candidate — freezing in a moving obstacle's path is how robots
            # die, so "stop" must win on predicted risk, never by default.
            u_now = float(state["vec"][7])
            if u_now > 0.15:
                return REOBSERVE
            r = risk.cpu().numpy().copy()
            r[np.isin(self._first, (4,))] += 1.0  # never freeze by default:
            # standing in traffic is how robots die; stop must win the main
            # scoring on predicted risk, not win escapes by underestimation.
            safest = int(np.argmin(r))
            return int(self._seqs[safest, 0])
        return int(self._seqs[best, 0])


class GeometricScorer:
    """Shared geometric scoring for baselines that predict explicit geometry
    (MPC on ground-truth dynamics, and the state/full WM variants if one wants
    to score them geometrically instead of via the shared risk head)."""

    def __init__(self, dt: float = 0.1, robot_radius: float = 0.3,
                 accel: float | None = 1.0, brake: float = 1.2,
                 speed_scale: float = 1.0):
        self.dt = dt
        self.r = robot_radius
        self.accel = accel
        self.brake = brake
        self.speed_scale = speed_scale

    def rollout_pose(self, seq: np.ndarray, v0: float = 0.0) -> np.ndarray:
        """Unicycle rollout of an action sequence in the robot frame (starts
        at origin, heading +x). Uses the NOMINAL inertia model — actions
        command target velocities, actual velocity integrates under
        accel/brake limits from v0. Inertia is known physics; mismatch
        (drag/slip/delay) deliberately is not."""
        pose = np.zeros(3)
        traj = np.zeros((len(seq), 2))
        v = float(v0)
        for t, a in enumerate(seq):
            _, v_cmd, w = ACTIONS[int(a)]
            v_cmd *= self.speed_scale
            if self.accel is not None:
                if v_cmd > v:
                    v = min(v + self.accel * self.dt, v_cmd)
                else:
                    v = max(v - self.brake * self.dt, v_cmd)
            else:
                v = v_cmd
            pose[2] += w * self.dt
            pose[0] += v * np.cos(pose[2]) * self.dt
            pose[1] += v * np.sin(pose[2]) * self.dt
            traj[t] = pose[:2]
        return traj

    def min_clearance(self, traj: np.ndarray, state: dict) -> float:
        """Min distance from trajectory to scan points and extrapolated tracks.

        Scan points near a tracked agent are excluded from the static set —
        otherwise every moving agent is double-counted as a frozen wall and
        the planner deadlocks next to it."""
        vec = state["vec"]
        tracks = []
        for k in range(K_TRACKS):
            row = vec[8 + k * TRACK_DIM: 8 + (k + 1) * TRACK_DIM]
            if np.any(row):
                tracks.append((row[:2].astype(np.float64), row[2:4].astype(np.float64),
                               float(row[4])))

        grid = state["grid"].reshape(GRID_SIZE, GRID_SIZE)
        cell = GRID_EXTENT / GRID_SIZE
        occ = np.argwhere(grid > 0.5)
        clear = np.inf
        if len(occ):
            pts = (occ[:, ::-1] + 0.5) * cell - GRID_EXTENT / 2  # (N,2) x,y robot frame
            static = np.ones(len(pts), dtype=bool)
            for p, _v, _r in tracks:
                static &= np.linalg.norm(pts - p, axis=-1) > 0.75
            if static.any():
                d = np.linalg.norm(traj[:, None, :] - pts[None, static, :], axis=-1)
                clear = min(clear, float(d.min()))
        for p, v_tr, r in tracks:
            steps = np.arange(1, len(traj) + 1)[:, None] * self.dt
            future = p[None, :] + v_tr[None, :] * steps
            d = np.linalg.norm(traj - future, axis=-1) - r
            clear = min(clear, float(d.min()))
        return clear

    def clearance_profile(self, traj: np.ndarray, state: dict) -> np.ndarray:
        """Running-min clearance up to each step: (H,). Same geometry as
        min_clearance, kept per-step so it can label 'risk by step k'."""
        vec = state["vec"]
        tracks = []
        for k in range(K_TRACKS):
            row = vec[8 + k * TRACK_DIM: 8 + (k + 1) * TRACK_DIM]
            if np.any(row):
                tracks.append((row[:2].astype(np.float64), row[2:4].astype(np.float64),
                               float(row[4])))
        H = len(traj)
        per_step = np.full(H, np.inf)
        grid = state["grid"].reshape(GRID_SIZE, GRID_SIZE)
        cell = GRID_EXTENT / GRID_SIZE
        occ = np.argwhere(grid > 0.5)
        if len(occ):
            pts = (occ[:, ::-1] + 0.5) * cell - GRID_EXTENT / 2
            static = np.ones(len(pts), dtype=bool)
            for p, _v, _r in tracks:
                static &= np.linalg.norm(pts - p, axis=-1) > 0.75
            if static.any():
                d = np.linalg.norm(traj[:, None, :] - pts[None, static, :], axis=-1)
                per_step = np.minimum(per_step, d.min(axis=1))
        steps = np.arange(1, H + 1)[:, None] * self.dt
        for p, v_tr, r in tracks:
            future = p[None, :] + v_tr[None, :] * steps
            per_step = np.minimum(per_step, np.linalg.norm(traj - future, axis=-1) - r)
        return np.minimum.accumulate(per_step)


class WMSensingController:
    """L4 hybrid: MPC keeps control authority; the learned WM only decides
    WHEN TO SENSE. Reobserve fires when the WM predicts elevated risk for
    the planned action while observation quality is poor — 'the model smells
    danger it cannot currently see'. Under impoverished default sensing the
    full learned controller collapses (0.43 vs MPC 0.85), but the sensing
    decision is exactly the narrow job the learned predictive uncertainty
    can still do."""

    def __init__(self, inner, model, risk_thr: float = 0.35,
                 u_thr: float = 0.20, horizon: int = 15):
        self.inner = inner
        self.model = model.eval()
        self.risk_thr = risk_thr
        self.u_thr = u_thr
        self.horizon = horizon

    @_no_grad
    def act(self, state: dict, obs: dict | None = None) -> int:
        try:
            a = self.inner.act(state, obs)
        except TypeError:
            a = self.inner.act(state)
        if float(state["vec"][7]) <= self.u_thr:
            return a
        vec = torch.as_tensor(state["vec"]).unsqueeze(0)
        grid = torch.as_tensor(state["grid"]).unsqueeze(0)
        h0 = self.model.encode(vec, grid)
        seq = torch.full((1, self.horizon), int(a), dtype=torch.long)
        out = self.model.rollout(h0, seq, decode=False)
        risk = float(torch.sigmoid(out["risk"]).max())
        return REOBSERVE if risk > self.risk_thr else a


class MPCController:
    """Non-learned baseline: true kinematics + constant-velocity obstacle
    prediction + scan-point static obstacles, scored like the WM controller."""

    def __init__(self, horizon: int = 10, dt: float = 0.1,
                 lambda_risk: float = 3.0, robot_radius: float = 0.3,
                 hard_margin: float = 0.08, soft_margin: float = 0.4,
                 accel: float | None = 1.0, brake: float = 1.2,
                 speed_scale: float = 1.0):
        self.scorer = GeometricScorer(dt=dt, robot_radius=robot_radius,
                                      accel=accel, brake=brake,
                                      speed_scale=speed_scale)
        self.horizon = horizon
        self.lambda_risk = lambda_risk
        self.r = robot_radius
        self.hard = robot_radius + hard_margin   # below this: infeasible
        self.soft = robot_radius + soft_margin   # below this: penalized
        self.dt = dt
        seqs, costs = candidate_sequences(horizon)
        keep = seqs[:, 0] != REOBSERVE  # MPC never reobserves; that's the point
        self._seqs, self._costs = seqs[keep], costs[keep]
        # Anti-chatter: under ramped acceleration, short-horizon progress of
        # from-rest arcs is small enough to tie with standing risk scores;
        # per-step re-decision then flips rotation direction forever (the
        # rotate-left/right limit cycle). A small incumbency bonus breaks
        # value ties toward commitment.
        self._last_action = None

    def act(self, state: dict) -> int:
        vec = state["vec"]
        goal_dist = vec[0] * 10.0
        goal_dir = np.array([vec[2], vec[1]])  # cos, sin of goal bearing
        v0 = float(vec[3])
        best_v, best_a = -np.inf, 4
        for seq, cost in zip(self._seqs, self._costs):
            # Trajectories depend on current velocity under inertia — no
            # precomputation. A braking robot still translates, so the
            # "stationary" hard-constraint exemption is by actual
            # displacement, not by action label.
            traj = self.scorer.rollout_pose(seq, v0=v0)
            stat = float(np.abs(traj).max()) < 1e-9
            clear = self.scorer.min_clearance(traj, state)
            if clear < self.hard and not stat:
                continue
            risk = float(np.clip((self.soft - clear) / (self.soft - self.hard), 0.0, 1.0))
            prog = min(float(traj[-1] @ goal_dir), goal_dist)
            v = prog - self.lambda_risk * risk - 0.3 * cost
            if int(seq[0]) == self._last_action and int(seq[0]) != 4:
                v += 0.08  # incumbency for MOTION only: stop needs no help
            if v > best_v:
                best_v, best_a = v, int(seq[0])
        self._last_action = best_a
        return best_a


class FrozenHazardMPC(MPCController):
    """Ablation that isolates anticipation alone: identical horizon,
    candidate structure, scorer and feasibility rule to the MPC, with only
    the hazard tracks' velocities zeroed (hazards treated as static)."""

    def act(self, state: dict) -> int:
        vec = np.array(state["vec"], copy=True)
        for k in range(K_TRACKS):
            base = 8 + k * TRACK_DIM
            vec[base + 2: base + 4] = 0.0
        return super().act({"vec": vec, "grid": state["grid"]})


class VOController(MPCController):
    """Velocity-obstacle instrument (Fiorini & Shiller, 1998) on the same
    primitives: a candidate primitive is infeasible if (a) its nominal
    1 s rollout violates the static/frozen-hazard clearance rule the DWA
    instrument uses, or (b) its mean velocity over the window lies inside
    any tracked hazard's velocity obstacle — the set of robot velocities
    whose relative motion against the hazard's constant-velocity track
    brings the combined disc (robot + hazard radius + margin) into contact
    within tau_vo seconds. Among feasible primitives it maximizes progress
    minus the soft clearance penalty and action cost; STOP if none is
    feasible. Predicts hazard motion linearly like the MPC, but with no
    multi-step rollout of the robot's own future decisions."""

    def __init__(self, horizon: int = 10, tau_vo: float = 2.5, vo_margin: float = 0.08, **kw):
        super().__init__(horizon=horizon, **kw)
        prims = np.array([[a] * horizon for a in (0, 1, 2, 3, 4, 5, 6)], dtype=np.int64)
        self._seqs, self._costs = prims, ACTION_COST[prims].mean(axis=1)
        self.tau_vo, self.vo_margin = tau_vo, vo_margin

    @staticmethod
    def _in_vo(p: np.ndarray, v_obs: np.ndarray, u: np.ndarray, R: float, tau: float) -> bool:
        v_rel = u - v_obs                       # robot velocity relative to the hazard
        a = float(v_rel @ v_rel)
        t = float(np.clip((p @ v_rel) / a, 0.0, tau)) if a > 1e-9 else 0.0
        return float(np.linalg.norm(p - v_rel * t)) < R

    def act(self, state: dict) -> int:
        vec = state["vec"]
        goal_dist = vec[0] * 10.0
        goal_dir = np.array([vec[2], vec[1]])
        v0 = float(vec[3])
        frozen = np.array(vec, copy=True)
        tracks = []
        for k in range(K_TRACKS):
            base = 8 + k * TRACK_DIM
            if vec[base + 4] > 0:               # radius > 0: an active track
                tracks.append((vec[base:base + 2].copy(), vec[base + 2:base + 4].copy(),
                               float(vec[base + 4]) + self.r + self.vo_margin))
            frozen[base + 2: base + 4] = 0.0
        frozen_state = {"vec": frozen, "grid": state["grid"]}
        window = self.horizon * self.dt
        best_v, best_a = -np.inf, 4
        for seq, cost in zip(self._seqs, self._costs):
            traj = self.scorer.rollout_pose(seq, v0=v0)
            stat = float(np.abs(traj).max()) < 1e-9
            clear = self.scorer.min_clearance(traj, frozen_state)
            if clear < self.hard and not stat:
                continue
            if not stat:
                u = np.asarray(traj[-1][:2]) / window
                if any(self._in_vo(p, vo, u, R, self.tau_vo) for p, vo, R in tracks):
                    continue
            risk = float(np.clip((self.soft - clear) / (self.soft - self.hard), 0.0, 1.0))
            prog = min(float(traj[-1] @ goal_dir), goal_dist)
            v = prog - self.lambda_risk * risk - 0.3 * cost
            if int(seq[0]) == self._last_action and int(seq[0]) != 4:
                v += 0.08
            if v > best_v:
                best_v, best_a = v, int(seq[0])
        self._last_action = best_a
        return best_a


class DWAController(MPCController):
    """DWA-style strong reactive instrument: dynamics-aware trajectory
    evaluation over a short window (1.0 s, one held primitive, the nominal
    ramp model) with every hazard FROZEN at its current position — the
    dynamic-window approach's static-obstacle assumption. It shares the
    MPC's scorer and feasibility rule, so comparing it with the MPC
    isolates 'anticipating the hazards' motion over the commitment horizon'
    from 'evaluating my own dynamics', and comparing it with the VFH-style
    reactive controller isolates the latter from none at all."""

    def __init__(self, horizon: int = 10, **kw):
        super().__init__(horizon=horizon, **kw)
        prims = np.array([[a] * horizon for a in (0, 1, 2, 3, 4, 5, 6)], dtype=np.int64)
        self._seqs, self._costs = prims, ACTION_COST[prims].mean(axis=1)

    def act(self, state: dict) -> int:
        vec = np.array(state["vec"], copy=True)
        for k in range(K_TRACKS):                       # freeze hazard motion
            base = 8 + k * TRACK_DIM
            vec[base + 2: base + 4] = 0.0
        return super().act({"vec": vec, "grid": state["grid"]})
