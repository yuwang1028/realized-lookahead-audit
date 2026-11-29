"""Observability-aware instrument wrappers (Experiment 3; post-hoc, defined
once in PAPER_EVIDENCE before any run). Rule A (sensor-horizon governor)
lives in the env and applies to both controllers; Rule B here applies to
MPC only, which is the controller that constraint-freezes.

Rule B — rotate-to-look: after `patience` consecutive STOP decisions with
the goal unreached, rotate toward the goal side so the forward sensor
sweeps the unobserved sector (REOBSERVE realized physically). Keep
rotating until the wrapped MPC itself picks a non-stop action.
"""
from __future__ import annotations

STOP, ROT_L, ROT_R = 4, 5, 6


class RotateToLookMPC:
    """Works for any inner controller: act(state) or act(state, obs)
    (the reactive instrument needs the scan). Same rule for both."""

    def __init__(self, mpc, patience: int = 10):
        self.mpc = mpc
        self.patience = patience
        self.n_stop = 0
        self.rotating = False

    def reset(self):
        self.n_stop, self.rotating = 0, False
        if hasattr(self.mpc, "_last_action"):
            self.mpc._last_action = None
        if hasattr(self.mpc, "_rot_dir"):
            self.mpc._rot_dir = None

    def act(self, state, obs=None) -> int:
        a = self.mpc.act(state, obs) if obs is not None else self.mpc.act(state)
        goal_dist = float(state["vec"][0]) * 10.0
        if a != STOP:
            self.n_stop, self.rotating = 0, False
            return a
        if goal_dist <= 0.6:
            return a
        self.n_stop += 1
        if self.n_stop >= self.patience or self.rotating:
            self.rotating = True
            sin_b = float(state["vec"][1])   # goal bearing: vec[1]=sin, vec[2]=cos
            return ROT_L if sin_b >= 0 else ROT_R
        return a
