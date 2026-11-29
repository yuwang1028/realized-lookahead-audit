"""Week-1 learned-WM causal diagnostic (pre-registered in PAPER_EVIDENCE).

Cells at one operating point, frozen-test seeds, 60 episodes each:
  A         learned WM ensemble through its own selector (failure baseline)
  B         A with ungated observation (no detect-range / line-of-sight gate)
  S         ANALYTIC per-candidate predictions through the SAME WM selector
  S-frozen  S with hazard velocities zeroed
  F         analytic MPC (reference)

S/S-frozen contain no learned network: they answer whether the selector
(scoring rule + tau escape + incumbency) or the learned prediction is the
bottleneck. Usage (on an Isaac instance):
  xvfb-run -a ~/isaac-venv/bin/python diag_week1.py --op 3 --cells A B S Sf F
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np

from ops import OPS


class AnalyticPredictorController:
    """The WMController's selection rule with analytic predictions:
    risk = MPC's soft-clearance risk per candidate (1 if infeasible),
    prog = end-of-horizon projected progress, unc = 0. Same candidate
    sequences (two-phase, horizon H), same V rule and tau escape."""

    def __init__(self, op, horizon=25, lambda_risk=4.0, lambda_cost=0.3,
                 incumbency=0.08, tau=-1.0, frozen=False):
        from drwm.controller import GeometricScorer, candidate_sequences, ACTION_COST, REOBSERVE
        from drwm.state import K_TRACKS, TRACK_DIM
        self.sc = GeometricScorer(robot_radius=0.30, accel=1.0, brake=float(op.brake_limit),
                                  speed_scale=op.speed_cap)
        seqs, _ = candidate_sequences(horizon)
        keep = seqs[:, 0] != REOBSERVE
        self.seqs = seqs[keep]; self.costs = ACTION_COST[self.seqs].mean(axis=1)
        self.first = self.seqs[:, 0]
        self.hard, self.soft = 0.30 + 0.08, 0.30 + 0.4
        self.lr, self.lc, self.inc, self.tau = lambda_risk, lambda_cost, incumbency, tau
        self.frozen, self.K, self.TD = frozen, K_TRACKS, TRACK_DIM
        self._last = None

    def reset(self):
        self._last = None

    def act(self, state):
        vec = np.array(state["vec"], copy=True)
        if self.frozen:
            for k in range(self.K):
                vec[8 + k * self.TD + 2: 8 + k * self.TD + 4] = 0.0
        st = {"vec": vec, "grid": state["grid"]}
        goal_dist = vec[0] * 10.0; goal_dir = np.array([vec[2], vec[1]]); v0 = float(vec[3])
        risk, prog = np.zeros(len(self.seqs)), np.zeros(len(self.seqs))
        for i, seq in enumerate(self.seqs):
            traj = self.sc.rollout_pose(seq, v0=v0)
            clear = self.sc.min_clearance(traj, st)
            risk[i] = 1.0 if clear < self.hard else float(np.clip((self.soft - clear) / (self.soft - self.hard), 0, 1))
            prog[i] = min(float(traj[-1] @ goal_dir), goal_dist)
        v = prog - self.lr * risk - self.lc * self.costs
        if self._last is not None:
            v = v + self.inc * ((self.first == self._last) & (self.first != 4))
        best = int(np.argmax(v))
        if v[best] < self.tau:                 # tau escape, as in WMController
            r = risk.copy(); r[self.first == 4] += 1.0
            best = int(np.argmin(r))
        self._last = int(self.first[best]) if v[best] >= self.tau else None
        return int(self.first[best])


def run(env, op, ctrl, episodes, needs_obs=False):
    from drwm.state import ObstacleTracker, build_state
    from drwm.metrics import bootstrap_ci
    rows, colls, touts = [], [], []
    for ep in range(episodes):
        obs = env.reset(seed=1_000_000 + ep)
        if hasattr(ctrl, "reset"):
            ctrl.reset()
        tracker = ObstacleTracker(dt=0.1); tracker.update(obs["detections"])
        done, step, action = False, 0, 4
        while not done:
            if step % op.replan_interval == 0:
                state = build_state(obs, tracker)
                action = ctrl.act(state, obs) if needs_obs else ctrl.act(state)
            obs, _, done, info = env.step(action); tracker.update(obs["detections"]); step += 1
        rows.append(float(info["success"])); colls.append(float(info["collision"])); touts.append(float(info["timeout"]))
        if (ep + 1) % 10 == 0:
            print(f"    {ep+1}/{episodes} succ {np.mean(rows):.2f} coll {np.mean(colls):.2f} tout {np.mean(touts):.2f}", flush=True)
    lo, hi = bootstrap_ci(np.array(rows))
    return {"success": float(np.mean(rows)), "ci": [lo, hi], "collision": float(np.mean(colls)),
            "timeout": float(np.mean(touts)), "n": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, default=3)
    ap.add_argument("--cells", nargs="+", default=["A", "B", "S", "Sf", "F"])
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--ckpt-dir", type=str, default="../ckpt/iwm_op3b_bc")
    ap.add_argument("--interv-gain", type=float, default=3.0)
    ap.add_argument("--out", type=str, default="results/diag_week1.json")
    args = ap.parse_args()
    op = OPS[args.op]
    from bridge import IsaacNavEnv
    from drwm.controller import WMController, MPCController, ControllerConfig
    from drwm.train import load_checkpoint

    out = {}
    env = IsaacNavEnv(op, seed=0)
    members = [load_checkpoint(p, device="cuda") for p in
               sorted(glob.glob(os.path.join(args.ckpt_dir, "iwm_state_s*.pt")))]
    wm_cfg = ControllerConfig(horizon=25, lambda_risk=4.0, lambda_unc=0.5, incumbency=0.08,
                              intervene_gain=args.interv_gain, device="cuda")
    for cell in args.cells:
        print(f"=== cell {cell} ===", flush=True)
        if cell == "A":
            res = run(env, op, WMController(members, wm_cfg), args.episodes)
        elif cell == "B":
            saved = (op.detect_range, env._los)
            op.detect_range = 1e9; env._los = lambda p, q: True
            res = run(env, op, WMController(members, wm_cfg), args.episodes)
            op.detect_range, env._los = saved
        elif cell == "S":
            res = run(env, op, AnalyticPredictorController(op), args.episodes)
        elif cell == "Sf":
            res = run(env, op, AnalyticPredictorController(op, frozen=True), args.episodes)
        elif cell == "F":
            res = run(env, op, MPCController(horizon=25, brake=float(op.brake_limit), accel=1.0,
                                             robot_radius=0.30, speed_scale=op.speed_cap), args.episodes)
        else:
            continue
        out[cell] = res
        print(f"CELL {cell}: success {res['success']:.3f} {[round(x,3) for x in res['ci']]} "
              f"coll {res['collision']:.2f} tout {res['timeout']:.2f}", flush=True)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=2)
    print("WEEK1 DONE", flush=True)


if __name__ == "__main__":
    main()
