"""Experiment C3-B (registered 2026-11-20): the 11-primitive action bank, installed at
runtime so that no earlier script changes. Seven original primitives + four new ones at
indices 8-11 (index 7 = reobserve stays unused). Planner constructors here give MPC the full
121-sequence two-phase bank and VO/DWA the 11 single-primitive candidates; the hold-aware
reactive planner is unchanged by design (its candidates are scan headings, not bank entries)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np

EXTRA = {8: ("forward_left_gentle", 0.9, 0.45), 9: ("forward_right_gentle", 0.9, -0.45),
         10: ("medium", 0.6, 0.0), 11: ("creep", 0.15, 0.0)}
EXTRA_COST = {8: 0.01, 9: 0.01, 10: 0.02, 11: 0.07}
PRIMS7 = [0, 1, 2, 3, 4, 5, 6]
PRIMS11 = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11]
_installed = False


def install():
    """Extend the 2D action table (used by the geometric scorer and build_state) and the Isaac
    bridge table, and the controller's ACTION_COST. Idempotent."""
    global _installed
    if _installed:
        return
    from drwm.envs import env as E
    from drwm import controller as C
    for k, v in EXTRA.items():
        E.ACTIONS[k] = v
    cost = np.zeros(12); cost[:len(C.ACTION_COST)] = C.ACTION_COST
    for k, v in EXTRA_COST.items():
        cost[k] = v
    C.ACTION_COST = cost
    try:
        import bridge as B
        for k, v in EXTRA.items():
            B.ACTIONS[k] = v
    except Exception:  # noqa: BLE001 - no Isaac here (local regression use)
        pass
    _installed = True


def two_phase(prims, horizon):
    half = horizon // 2
    return np.asarray([[a1] * half + [a2] * (horizon - half) for a1 in prims for a2 in prims], dtype=np.int64)


def build_analytic(op, prims):
    """MPC / VO / DWA / hold-aware reactive with the candidate set `prims` (7 or 11).
    Identical hyper-parameters to exp_a_pilot.build_planners."""
    install()
    from drwm import controller as C
    from drwm.controller import MPCController, VOController, DWAController
    FreshReactive = _fresh_reactive_class()
    a_brake = float(op.brake_limit); hold_rt = 0.15 + op.replan_interval * 0.1
    mpc = MPCController(horizon=25, brake=a_brake, accel=1.0, robot_radius=0.30, speed_scale=op.speed_cap)
    seqs = two_phase(prims, 25); mpc._seqs, mpc._costs = seqs, C.ACTION_COST[seqs].mean(axis=1)
    vo = VOController(brake=a_brake, accel=1.0, robot_radius=0.30, speed_scale=op.speed_cap)
    dwa = DWAController(brake=a_brake, accel=1.0, robot_radius=0.30, speed_scale=op.speed_cap)
    for c in (vo, dwa):
        p = np.asarray([[a] * c.horizon for a in prims], dtype=np.int64); c._seqs, c._costs = p, C.ACTION_COST[p].mean(axis=1)
    rea = FreshReactive(brake=a_brake, robot_radius=0.45, react_time=hold_rt)
    return {"mpc": mpc, "vo": vo, "dwa": dwa, "reactive": rea}


def _fresh_reactive_class():
    from drwm.baselines import ReactiveController

    class FreshReactive(ReactiveController):
        """Amendment A1/A2 (registered 2026-11-20 before the formal launch): the VFH rule's committed
        rotation direction is cleared by reset(), so a decision-state choice and every branch
        continuation start without a direction carried over from an unrelated earlier rollout.
        Within a closed-loop episode the commitment behaves exactly as before."""
        def reset(self):
            self._rot_dir = None
    return FreshReactive
