"""Week-2 selector-repair ladder (pre-registered in PAPER_EVIDENCE).

Analytic per-candidate predictions through the WM selector, with repairs
switched in one at a time, each run with dynamic (constant-velocity) and
frozen hazard prediction; the analytic MPC as reference on the SAME dev
seeds; and A' = the existing learned ensemble through the repaired (S2)
selector. DEV seeds 2e6+ep — disjoint from the frozen test (1e6+ep).

  S0   current V rule (= Week-1 cell S)                      control
  S1   + hard feasibility gate: reject any candidate whose running-min
       clearance over the WHOLE predicted trajectory < 0.38 m; if no
       candidate is feasible, fallback = max-clearance candidate       gate only
  S1e  S1 + MPC escape/feasibility logic: stationary exemption, no tau
       escape, all-infeasible fallback = stop                          escape
  S2   S1e + MPC scoring (lambda_risk 3.0)  — by construction this is the
       MPC through the selector code path; S2 == F is the ladder check
  F    analytic MPC (reference, same dev seeds)
  Ap   learned ensemble through the S2 selector (gate on predicted risk
       >= R_GATE, pure-stop exemption at rest, fallback stop, lambda 3.0,
       no tau escape, no intervene head)

Per-episode outcomes are saved so same-seed paired bootstraps can be run
(scripts/diag_week2_analyze.py). Usage:
  xvfb-run -a ~/isaac-venv/bin/python diag_week2.py --op 3 \
      --cells S0d S1d S2d Fd Ap S0f S1f S2f S1ed S1ef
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

R_GATE = 0.9        # learned-risk analog of "clearance <= hard" (label ramp hits 1 there)
TAU = -1.0          # as in Week-1 cell S / WMController(tau) used there
DEV_SEED0 = 2_000_000


class LadderController:
    def __init__(self, op, version, frozen=False, horizon=25):
        from drwm.controller import GeometricScorer, candidate_sequences, ACTION_COST, REOBSERVE
        from drwm.state import K_TRACKS, TRACK_DIM
        assert version in ("S0", "S1", "S1e", "S2", "G")   # G = gate-only (no soft risk term)
        self.version = version
        self.gate = version != "S0"
        self.mpc_escape = version in ("S1e", "S2")
        self.lr = 3.0 if version == "S2" else 0.0 if version == "G" else 4.0
        self.lc, self.inc = 0.3, 0.08
        self.sc = GeometricScorer(robot_radius=0.30, accel=1.0, brake=float(op.brake_limit),
                                  speed_scale=op.speed_cap)
        seqs, _ = candidate_sequences(horizon)
        keep = seqs[:, 0] != REOBSERVE
        self.seqs = seqs[keep]; self.costs = ACTION_COST[self.seqs].mean(axis=1)
        self.first = self.seqs[:, 0]
        self.hard, self.soft = 0.30 + 0.08, 0.30 + 0.4
        self.frozen, self.K, self.TD = frozen, K_TRACKS, TRACK_DIM
        self.reset()

    def reset(self):
        self._last = None
        self.n_dec = 0; self.n_fallback = 0; self.n_escape = 0; self.gated_frac = 0.0

    def act(self, state):
        vec = np.array(state["vec"], copy=True)
        if self.frozen:
            for k in range(self.K):
                vec[8 + k * self.TD + 2: 8 + k * self.TD + 4] = 0.0
        st = {"vec": vec, "grid": state["grid"]}
        goal_dist = vec[0] * 10.0; goal_dir = np.array([vec[2], vec[1]]); v0 = float(vec[3])
        n = len(self.seqs)
        risk, prog, clear, stat = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, bool)
        for i, seq in enumerate(self.seqs):
            traj = self.sc.rollout_pose(seq, v0=v0)
            stat[i] = float(np.abs(traj).max()) < 1e-9
            clear[i] = self.sc.min_clearance(traj, st)          # running min over the whole trajectory
            risk[i] = 1.0 if clear[i] < self.hard else float(np.clip((self.soft - clear[i]) / (self.soft - self.hard), 0, 1))
            prog[i] = min(float(traj[-1] @ goal_dir), goal_dist)
        self.n_dec += 1
        if self.gate:
            feas = clear >= self.hard
            if self.mpc_escape:
                feas |= stat
            self.gated_frac += 1.0 - feas.mean()
            if not feas.any():                                   # pre-defined fallback
                self.n_fallback += 1
                a = 4 if self.mpc_escape else int(self.first[int(np.argmax(clear))])
                self._last = a if self.mpc_escape else None
                return a
        else:
            feas = np.ones(n, bool)
        v = prog - self.lr * risk - self.lc * self.costs
        if self._last is not None:
            v = v + self.inc * ((self.first == self._last) & (self.first != 4))
        v = np.where(feas, v, -np.inf)
        best = int(np.argmax(v))
        if not self.mpc_escape and v[best] < TAU:                # tau escape (S0, S1)
            self.n_escape += 1
            r = np.where(feas, risk, np.inf); r = r + (self.first == 4)
            best = int(np.argmin(r)); self._last = None
            return int(self.first[best])
        self._last = int(self.first[best])
        return int(self.first[best])

    def stats(self):
        d = max(self.n_dec, 1)
        return {"fallback_rate": self.n_fallback / d, "escape_rate": self.n_escape / d,
                "gated_frac": self.gated_frac / d}


class RepairedWMController:
    """Learned ensemble predictions through the S2 selector."""

    def __init__(self, members, horizon=25, device="cuda", selector="S2", frozen=False, gate=R_GATE):
        import torch
        from drwm.controller import candidate_sequences, ACTION_COST, REOBSERVE
        from drwm.state import K_TRACKS, TRACK_DIM
        self.torch = torch
        self.models = [m.eval() for m in members]
        seqs, _ = candidate_sequences(horizon)
        keep = seqs[:, 0] != REOBSERVE
        seqs = seqs[keep]
        self.seqs_t = torch.as_tensor(seqs, device=device)
        self.costs = ACTION_COST[seqs].mean(axis=1)
        self.first = seqs[:, 0]; self.pure_stop = (seqs == 4).all(axis=1)
        self.device = device
        assert selector in ("S1", "S2", "G")
        self.selector, self.frozen, self.K, self.TD = selector, frozen, K_TRACKS, TRACK_DIM
        self.gate_th = float(gate)
        # S2-analog: MPC scoring/escape (lambda 3, stop fallback, no tau).
        # S1-analog (the Week-2 winner): lambda 4, min-risk fallback, tau escape.
        # G: gate-only — S1 logic with NO soft risk term (lambda 0).
        self.lr = {"S1": 4.0, "S2": 3.0, "G": 0.0}[selector]
        self.lu, self.lc, self.inc = 0.5, 0.3, 0.08
        self.reset()

    def reset(self):
        self._last = None
        self.n_dec = 0; self.n_fallback = 0; self.n_escape = 0; self.gated_frac = 0.0

    def act(self, state):
        torch = self.torch
        v_np = np.array(state["vec"], copy=True)
        if self.frozen:
            for k in range(self.K):
                v_np[8 + k * self.TD + 2: 8 + k * self.TD + 4] = 0.0
        with torch.no_grad():
            vec = torch.as_tensor(v_np, device=self.device).unsqueeze(0)
            grid = torch.as_tensor(state["grid"], device=self.device).unsqueeze(0)
            n = len(self.seqs_t)
            risks, progs, uncs = [], [], []
            for m in self.models:
                h0 = m.encode(vec, grid)
                out = m.rollout(h0.repeat(n, 1), self.seqs_t, decode=False)
                risks.append(torch.sigmoid(out["risk"]).max(dim=1).values)
                progs.append(out["prog_mu"][:, -1])
                uncs.append(out["prog_logvar"].exp().sqrt().mean(dim=1))
            risk = torch.stack(risks).mean(0).cpu().numpy()
            prog = torch.stack(progs).mean(0).cpu().numpy()
            unc = torch.stack(uncs).mean(0).cpu().numpy()
            if len(self.models) > 1:
                unc = unc + torch.stack(progs).std(0).cpu().numpy()
        self.n_dec += 1
        if self.selector == "S2":
            at_rest = float(state["vec"][3]) < 0.05
            feas = (risk < self.gate_th) | (self.pure_stop & at_rest)
        else:
            feas = risk < self.gate_th
        self.gated_frac += 1.0 - feas.mean()
        if not feas.any():
            self.n_fallback += 1
            if self.selector == "S2":
                self._last = 4; return 4
            self._last = None; return int(self.first[int(np.argmin(risk))])
        v = prog - self.lr * risk - self.lu * unc - self.lc * self.costs
        if self._last is not None:
            v = v + self.inc * ((self.first == self._last) & (self.first != 4))
        v = np.where(feas, v, -np.inf)
        best = int(np.argmax(v))
        if self.selector in ("S1", "G") and v[best] < TAU:
            self.n_escape += 1
            r = np.where(feas, risk, np.inf) + (self.first == 4)
            self._last = None; return int(self.first[int(np.argmin(r))])
        self._last = int(self.first[best])
        return int(self.first[best])

    stats = LadderController.stats


def run(env, op, ctrl, episodes):
    from drwm.state import ObstacleTracker, build_state
    eps = []
    for ep in range(episodes):
        seed = DEV_SEED0 + ep
        obs = env.reset(seed=seed)
        ctrl.reset()
        tracker = ObstacleTracker(dt=0.1); tracker.update(obs["detections"])
        done, step, action = False, 0, 4
        while not done:
            if step % op.replan_interval == 0:
                action = ctrl.act(build_state(obs, tracker))
            obs, _, done, info = env.step(action); tracker.update(obs["detections"]); step += 1
        row = {"seed": seed, "success": float(info["success"]), "collision": float(info["collision"]),
               "timeout": float(info["timeout"]), "steps": step}
        if hasattr(ctrl, "stats"):
            row.update(ctrl.stats())
        eps.append(row)
        if (ep + 1) % 10 == 0:
            print(f"    {ep+1}/{episodes} succ {np.mean([e['success'] for e in eps]):.2f} "
                  f"coll {np.mean([e['collision'] for e in eps]):.2f} "
                  f"tout {np.mean([e['timeout'] for e in eps]):.2f}", flush=True)
    agg = {k: float(np.mean([e[k] for e in eps])) for k in eps[0] if k not in ("seed",)}
    agg["n"] = len(eps); agg["episodes"] = eps
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, default=3)
    ap.add_argument("--cells", nargs="+", default=["S0d", "S1d", "S2d", "Fd", "Ap", "S0f", "S1f", "S2f", "S1ed", "S1ef"])
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--ckpt-dir", type=str, default="../ckpt/iwm_op3b_bc")
    ap.add_argument("--out", type=str, default="results/diag_week2.json")
    ap.add_argument("--gate", type=float, default=R_GATE, help="learned-risk gate threshold for Ap* cells")
    args = ap.parse_args()
    op = OPS[args.op]
    from bridge import IsaacNavEnv
    from drwm.controller import MPCController

    out = json.load(open(args.out)) if os.path.exists(args.out) else {}
    env = IsaacNavEnv(op, seed=0)
    members = None
    for cell in args.cells:
        if cell in out:
            print(f"=== cell {cell} (cached) ===", flush=True); continue
        print(f"=== cell {cell} ===", flush=True)
        if cell == "Fd":
            ctrl = MPCController(horizon=25, brake=float(op.brake_limit), accel=1.0,
                                 robot_radius=0.30, speed_scale=op.speed_cap)
            ctrl.reset = lambda: setattr(ctrl, "_last_action", None)
        elif cell.startswith("Ap"):
            # Ap = S2-analog (Week-2); Ap1d / Ap1f = S1-analog, dynamic / frozen hazards
            from drwm.train import load_checkpoint
            if members is None:
                members = [load_checkpoint(p, device="cuda") for p in
                           sorted(glob.glob(os.path.join(args.ckpt_dir, "iwm_state_s*.pt")))]
            # Ap1* = S1-analog, ApG* = gate-only, Ap* = S2-analog; trailing f = frozen hazards
            sel = "S1" if cell.startswith("Ap1") else "G" if cell.startswith("ApG") else "S2"
            ctrl = RepairedWMController(members, selector=sel, frozen=cell.endswith("f"), gate=args.gate)
        else:
            version, mode = cell[:-1], cell[-1]
            ctrl = LadderController(op, version, frozen=(mode == "f"))
        res = run(env, op, ctrl, args.episodes)
        out[cell] = res
        print(f"CELL {cell}: success {res['success']:.3f} coll {res['collision']:.2f} tout {res['timeout']:.2f} "
              f"fallback {res.get('fallback_rate', 0):.3f} escape {res.get('escape_rate', 0):.3f} "
              f"gated {res.get('gated_frac', 0):.2f}", flush=True)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=1)
    print("WEEK2 DONE", flush=True)


if __name__ == "__main__":
    main()
