"""Week-4 (pre-registered in PAPER_EVIDENCE, 2026-11-08).

Step 1  noise-tolerance curve: the Week-2 S1 analytic controller with a
        state-level Gaussian perturbation of every track (position sigma_p per
        axis, velocity sigma_p / 1 s), drawn ONCE per decision and shared by
        all 48 candidates.  Cells N010 N020 N030 N050 (sigma_p in m, dynamic).
Step 3  decoded-geometry controller: the S1 selector driven by clearance
        computed from the learned "state" members' DECODED future tracks
        (ensemble mean), static clearance from the analytic rollout vs the
        current grid; the learned risk head is bypassed.  Cells Dd / Df
        (dynamic / frozen input velocities).  No training.
Step 3 (4b)  Rd / Rf: analytic CV extrapolation + learned residual head (ckpt/iwm_op3b_w4).
        Rf2: distribution-matched frozen control — input untouched, hazards held at t=0 in the clearance.
Dev seeds 2e6+ep, same as Weeks 2-3.  Usage:
  xvfb-run -a ~/isaac-venv/bin/python diag_week4.py --op 3 --cells N010 N020 N030 N050
  xvfb-run -a ~/isaac-venv/bin/python diag_week4.py --op 3 --cells Dd Df
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from ops import OPS
from diag_week2 import LadderController, run, TAU

HARD, SOFT = 0.38, 0.70


class NoisyLadderController(LadderController):
    """S1 with a state-level perturbation of the input tracks (model-error surrogate)."""

    def __init__(self, op, sigma_p, seed=0, **kw):
        super().__init__(op, "S1", **kw)
        self.sigma = float(sigma_p); self.rng = np.random.default_rng(seed)

    def act(self, state):
        vec = np.array(state["vec"], copy=True)
        for k in range(self.K):
            row = slice(8 + k * self.TD, 8 + (k + 1) * self.TD)
            if np.any(vec[row]):
                vec[8 + k * self.TD: 8 + k * self.TD + 2] += self.rng.normal(0, self.sigma, 2)
                vec[8 + k * self.TD + 2: 8 + k * self.TD + 4] += self.rng.normal(0, self.sigma, 2)   # sigma_p / 1 s
        return super().act({"vec": vec, "grid": state["grid"]})


class DecodedGeometryController:
    """S1 selector on clearance from the learned members' decoded future tracks."""

    def __init__(self, members, op, horizon=25, device="cuda", frozen=False, geom_frozen=False):
        import torch
        self.geom_frozen = geom_frozen   # Rf2: input intact, hazards held at t=0 positions in the clearance, residual ignored
        from drwm.controller import GeometricScorer, candidate_sequences, ACTION_COST, REOBSERVE
        from drwm.state import K_TRACKS, TRACK_DIM, GRID_SIZE, GRID_EXTENT
        self.torch = torch; self.models = [m.eval() for m in members]
        seqs, _ = candidate_sequences(horizon); seqs = seqs[seqs[:, 0] != REOBSERVE]
        self.seqs = seqs; self.seqs_t = torch.as_tensor(seqs, device=device)
        self.costs = ACTION_COST[seqs].mean(axis=1); self.first = seqs[:, 0]
        self.sc = GeometricScorer(robot_radius=0.30, accel=1.0, brake=float(op.brake_limit), speed_scale=op.speed_cap)
        self.K, self.TD, self.GS, self.GE = K_TRACKS, TRACK_DIM, GRID_SIZE, GRID_EXTENT
        self.device, self.frozen = device, frozen
        self.lr, self.lc, self.inc = 4.0, 0.3, 0.08
        self.reset()

    def reset(self):
        self._last = None
        self.n_dec = 0; self.n_fallback = 0; self.n_escape = 0; self.gated_frac = 0.0; self.n_disagree = 0

    def _static(self, vec, grid, trajs):
        g = grid.reshape(self.GS, self.GS); cell = self.GE / self.GS
        occ = np.argwhere(g > 0.5); C = len(trajs); out = np.full(C, np.inf)
        if not len(occ):
            return out
        pts = (occ[:, ::-1] + 0.5) * cell - self.GE / 2
        static = np.ones(len(pts), bool)
        for k in range(self.K):
            r = vec[8 + k * self.TD: 8 + (k + 1) * self.TD]
            if np.any(r):
                static &= np.linalg.norm(pts - r[:2], axis=-1) > 0.75
        if not static.any():
            return out
        P = pts[static]
        for i in range(C):
            out[i] = np.linalg.norm(trajs[i][:, None, :] - P[None], axis=-1).min()
        return out

    def act(self, state):
        torch = self.torch
        vec = np.array(state["vec"], copy=True)
        if self.frozen:
            for k in range(self.K):
                vec[8 + k * self.TD + 2: 8 + k * self.TD + 4] = 0.0
        goal_dist = vec[0] * 10.0; goal_dir = np.array([vec[2], vec[1]]); v0 = float(vec[3])
        n = len(self.seqs); T = self.seqs.shape[1]
        present = np.array([np.any(vec[8 + k * self.TD: 8 + (k + 1) * self.TD]) for k in range(self.K)])
        with torch.no_grad():
            vt = torch.as_tensor(vec, device=self.device).unsqueeze(0); gt = torch.as_tensor(state["grid"], device=self.device).unsqueeze(0)
            preds = []
            for m in self.models:
                out = m.rollout(m.encode(vt, gt).repeat(n, 1), self.seqs_t, decode=True)
                preds.append(out["state"].cpu().numpy())                        # (n, T, 32)
            pred = np.stack(preds).mean(0)
        rows = pred[..., 8:8 + self.K * self.TD].reshape(n, T, self.K, self.TD)
        if present.any():
            d = np.linalg.norm(rows[..., 0:2], axis=-1) - np.clip(rows[..., 4], 0.05, 1.0)     # (n,T,K)
            d = np.where(present[None, None], d, np.inf)
            dyn = d.min(axis=(1, 2))
        else:
            dyn = np.full(n, np.inf)
        trajs = [self.sc.rollout_pose(s, v0=v0) for s in self.seqs]
        stat = self._static(vec, state["grid"], trajs)
        clear = np.minimum(stat, dyn)
        # analytic clearance for the disagreement diagnostic only (not used for control)
        an = np.array([self.sc.min_clearance(tr, {"vec": vec, "grid": state["grid"]}) for tr in trajs])
        self.n_disagree += int(((clear < HARD) != (an < HARD)).mean() > 0)
        risk = np.where(clear < HARD, 1.0, np.clip((SOFT - clear) / (SOFT - HARD), 0, 1))
        prog = np.array([min(float(tr[-1] @ goal_dir), goal_dist) for tr in trajs])
        self.n_dec += 1
        feas = clear >= HARD
        self.gated_frac += 1.0 - feas.mean()
        if not feas.any():
            self.n_fallback += 1; self._last = None
            return int(self.first[int(np.argmax(clear))])
        v = prog - self.lr * risk - self.lc * self.costs
        if self._last is not None:
            v = v + self.inc * ((self.first == self._last) & (self.first != 4))
        v = np.where(feas, v, -np.inf)
        best = int(np.argmax(v))
        if v[best] < TAU:
            self.n_escape += 1
            r = np.where(feas, risk, np.inf) + (self.first == 4)
            self._last = None; return int(self.first[int(np.argmin(r))])
        self._last = int(self.first[best]); return int(self.first[best])

    def stats(self):
        d = max(self.n_dec, 1)
        return {"fallback_rate": self.n_fallback / d, "escape_rate": self.n_escape / d,
                "gated_frac": self.gated_frac / d, "gate_disagree_rate": self.n_disagree / d}


class ResidualGeometryController(DecodedGeometryController):
    """S1 selector on clearance from analytic CV extrapolation + the learned residual head (Week-4b).
    alpha (Experiment C1, 2026-11-17): the predicted hazard position is CV + alpha * residual. alpha=1 is Rd
    unchanged; alpha=0 (cell R0) keeps every input, the CV extrapolation, the static clearance, the selector and
    the model inference identical and only discards the residual output. Rf/Rf2 are untouched."""
    alpha = 1.0

    def act(self, state):
        torch = self.torch
        vec = np.array(state["vec"], copy=True)
        if self.frozen:
            for k in range(self.K):
                vec[8 + k * self.TD + 2: 8 + k * self.TD + 4] = 0.0
        goal_dist = vec[0] * 10.0; goal_dir = np.array([vec[2], vec[1]]); v0 = float(vec[3])
        n = len(self.seqs); T = self.seqs.shape[1]
        rows0 = vec[8:8 + self.K * self.TD].reshape(self.K, self.TD); present = np.any(rows0 != 0, axis=1)
        trajs = [self.sc.rollout_pose(s, v0=v0) for s in self.seqs]
        if present.any():
            with torch.no_grad():
                vt = torch.as_tensor(vec, device=self.device).unsqueeze(0); gt = torch.as_tensor(state["grid"], device=self.device).unsqueeze(0)
                res = np.stack([m.rollout(m.encode(vt, gt).repeat(n, 1), self.seqs_t, decode=False, with_resid=True)["resid"].cpu().numpy()
                                for m in self.models]).mean(0).reshape(n, T, self.K, 2)
            # CV extrapolation in the t=0 frame, converted to the frame at step t using each candidate's rolled pose
            steps = np.arange(1, T + 1)[:, None, None] * 0.1
            vel = np.zeros_like(rows0[:, 2:4]) if self.geom_frozen else rows0[:, 2:4]
            cv0 = rows0[None, :, 0:2] + vel[None] * steps                                             # (T,K,2)
            if self.geom_frozen:
                res = np.zeros_like(res)
            from drwm.envs.env import ACTIONS
            dyn = np.full(n, np.inf)
            for i, s in enumerate(self.seqs):
                th = np.cumsum([ACTIONS[int(a)][2] * 0.1 for a in s]); tr = trajs[i]
                dx = cv0[..., 0] - tr[:, None, 0]; dy = cv0[..., 1] - tr[:, None, 1]
                c, sn = np.cos(-th)[:, None], np.sin(-th)[:, None]
                cvk = np.stack([c * dx - sn * dy, sn * dx + c * dy], axis=-1) + self.alpha * res[i]  # (T,K,2)
                d = np.linalg.norm(cvk, axis=-1) - rows0[None, :, 4]
                dyn[i] = np.where(present[None], d, np.inf).min()
        else:
            dyn = np.full(n, np.inf)
        stat = self._static(vec, state["grid"], trajs)
        clear = np.minimum(stat, dyn)
        an = np.array([self.sc.min_clearance(tr, {"vec": vec, "grid": state["grid"]}) for tr in trajs])
        self.n_disagree += int(((clear < HARD) != (an < HARD)).mean() > 0)
        risk = np.where(clear < HARD, 1.0, np.clip((SOFT - clear) / (SOFT - HARD), 0, 1))
        prog = np.array([min(float(tr[-1] @ goal_dir), goal_dist) for tr in trajs])
        self.n_dec += 1
        feas = clear >= HARD
        self.gated_frac += 1.0 - feas.mean()
        if not feas.any():
            self.n_fallback += 1; self._last = None
            return int(self.first[int(np.argmax(clear))])
        v = prog - self.lr * risk - self.lc * self.costs
        if self._last is not None:
            v = v + self.inc * ((self.first == self._last) & (self.first != 4))
        v = np.where(feas, v, -np.inf)
        best = int(np.argmax(v))
        if v[best] < TAU:
            self.n_escape += 1
            r = np.where(feas, risk, np.inf) + (self.first == 4)
            self._last = None; return int(self.first[int(np.argmin(r))])
        self._last = int(self.first[best]); return int(self.first[best])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, default=3)
    ap.add_argument("--cells", nargs="+", default=["N010", "N020", "N030", "N050", "Dd", "Df"])
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--ckpt-dir", type=str, default="../ckpt/iwm_op3b_bc")
    ap.add_argument("--resid-ckpt-dir", type=str, default="../ckpt/iwm_op3b_w4", help="Week-4b checkpoints for the R* cells")
    ap.add_argument("--out", type=str, default="results/diag_week4.json")
    ap.add_argument("--seed-offset", type=int, default=0, help="episode-index offset into the seed block (Week-4c replication: 60)")
    ap.add_argument("--seed-base", type=int, default=2_000_000, help="seed block base: 2e6 = dev, 1e6 = FROZEN TEST (one run only)")
    args = ap.parse_args()
    op = OPS[args.op]
    import diag_week2; diag_week2.DEV_SEED0 = args.seed_base + args.seed_offset   # run() reads the module global
    print(f"seed block: {diag_week2.DEV_SEED0} .. {diag_week2.DEV_SEED0 + args.episodes - 1}", flush=True)
    from bridge import IsaacNavEnv
    out = json.load(open(args.out)) if os.path.exists(args.out) else {}
    env = IsaacNavEnv(op, seed=0); members = None
    for cell in args.cells:
        if cell in out:
            print(f"=== cell {cell} (cached) ===", flush=True); continue
        print(f"=== cell {cell} ===", flush=True)
        if cell.startswith("N"):
            ctrl = NoisyLadderController(op, sigma_p=int(cell[1:]) / 100.0, seed=int(cell[1:]))
        elif cell == "RH":   # must precede the R* prefix branch
            # P1 (2026-11-19): learned scalar-risk head through the same S1 selector (the Ap1d configuration of Table 3)
            from drwm.train import load_checkpoint
            from diag_week2 import RepairedWMController
            mem = [load_checkpoint(p, device="cuda") for p in sorted(glob.glob(os.path.join(args.ckpt_dir, "iwm_state_s*.pt")))]
            ctrl = RepairedWMController(mem, selector="S1", device="cuda")
        elif cell.startswith("D") or cell.startswith("R"):
            from drwm.train import load_checkpoint
            cdir = args.resid_ckpt_dir if cell.startswith("R") else args.ckpt_dir
            mem = [load_checkpoint(p, device="cuda") for p in sorted(glob.glob(os.path.join(cdir, "iwm_state_s*.pt")))]
            cls = ResidualGeometryController if cell.startswith("R") else DecodedGeometryController
            ctrl = cls(mem, op, frozen=cell.endswith("f"), geom_frozen=cell.endswith("f2")) if cls is ResidualGeometryController else cls(mem, op, frozen=cell.endswith("f"))
            if cell == "R0":
                ctrl.alpha = 0.0                                   # Experiment C1: residual output disabled, nothing else
        elif cell in ("S1d", "S1f"):
            ctrl = LadderController(op, "S1", frozen=cell.endswith("f"))      # analytic S1 reference on the chosen seed block
        else:
            raise SystemExit(f"unknown cell {cell}")
        res = run(env, op, ctrl, args.episodes); out[cell] = res
        print(f"CELL {cell}: success {res['success']:.3f} coll {res['collision']:.2f} tout {res['timeout']:.2f} "
              f"fallback {res.get('fallback_rate', 0):.3f} escape {res.get('escape_rate', 0):.3f} gated {res.get('gated_frac', 0):.2f} "
              f"disagree {res.get('gate_disagree_rate', 0):.2f}", flush=True)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=1)
    print("WEEK4 DONE", flush=True)


if __name__ == "__main__":
    main()
