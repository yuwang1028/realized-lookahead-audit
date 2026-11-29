"""Week-4 Step 2b — decoded-geometry clearance on the 98 Phase A states
(pre-registered in PAPER_EVIDENCE 2026-11-08). Same replay as
diag_week3_offline.py; records, per state and per 48 candidates: analytic
running-min clearance, DECODED-geometry clearance (ensemble mean of the
"state" members' decoded tracks + analytic static clearance), per-member
decoded clearance, the learned risk-head value, and the 7 TRUE per-primitive
labels. Statistics (episode-clustered AUC / gate recall, late vs early) are
computed locally by scripts/week4_phaseA_analyze.py.
Usage: xvfb-run -a ~/isaac-venv/bin/python diag_week4_offline.py --op 3
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
from ops import OPS
from replay_branch import run_prefix, PRIMS
from diag_week4 import DecodedGeometryController, HARD

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, default=3)
    ap.add_argument("--ckpt-dir", type=str, default="../ckpt/iwm_op3b_bc")
    ap.add_argument("--episodes-file", type=str, default="results/phaseA/episodes.json")
    ap.add_argument("--branches-file", type=str, default="results/phaseA/branches.json")
    ap.add_argument("--out", type=str, default="results/diag_week4_offline.json")
    ap.add_argument("--mode", type=str, default="decode", choices=["decode", "resid"])
    args = ap.parse_args()
    op = OPS[args.op]
    from bridge import IsaacNavEnv
    from drwm.controller import GeometricScorer
    from drwm.state import build_state, K_TRACKS, TRACK_DIM
    from drwm.train import load_checkpoint

    episodes = {e["ep"]: e for e in json.load(open(args.episodes_file))}
    branches = json.load(open(args.branches_file))
    members = [load_checkpoint(p, device=DEV).eval() for p in sorted(glob.glob(os.path.join(args.ckpt_dir, "iwm_state_s*.pt")))]
    dg = DecodedGeometryController(members, op, device=DEV)          # reuse its geometry code; no control here
    scorer = GeometricScorer(robot_radius=0.30, accel=1.0, brake=float(op.brake_limit), speed_scale=op.speed_cap)
    seqs = dg.seqs; seqs_t = dg.seqs_t; n, T = seqs.shape
    env = IsaacNavEnv(op, seed=0)
    out = {"members": len(members), "seqs": seqs.tolist(), "states": []}
    for i, b in enumerate(branches):
        prefix = episodes[b["ep"]]["actions"][:b["step"]]
        obs, tracker, done, info = run_prefix(env, b["seed"], prefix)
        if done:
            print(f"  state {i}: prefix ended early, skipped", flush=True); continue
        st = build_state(obs, tracker); vec = st["vec"]; v0 = float(vec[3])
        present = np.array([np.any(vec[8 + k * TRACK_DIM: 8 + (k + 1) * TRACK_DIM]) for k in range(K_TRACKS)])
        with torch.no_grad():
            vt = torch.as_tensor(vec, device=DEV).unsqueeze(0); gt = torch.as_tensor(st["grid"], device=DEV).unsqueeze(0)
            preds, risks = [], []
            for m in members:
                o = m.rollout(m.encode(vt, gt).repeat(n, 1), seqs_t, decode=True, with_resid=(args.mode == "resid"))
                preds.append((o["resid"] if args.mode == "resid" else o["state"]).cpu().numpy()); risks.append(torch.sigmoid(o["risk"]).max(dim=1).values.cpu().numpy())
        preds = np.stack(preds)                                                   # (M,n,T,32) or (M,n,T,K*2)
        trajs = [scorer.rollout_pose(s, v0=v0) for s in seqs]
        stat = dg._static(vec, st["grid"], trajs)
        rows0 = vec[8:8 + K_TRACKS * TRACK_DIM].reshape(K_TRACKS, TRACK_DIM)
        from drwm.envs.env import ACTIONS
        cv0 = rows0[None, :, 0:2] + rows0[None, :, 2:4] * (np.arange(1, T + 1)[:, None, None] * 0.1)   # (T,K,2) frame t=0
        def dyn_of(pred):
            if not present.any():
                return np.full(n, np.inf)
            if args.mode == "resid":
                res = pred.reshape(n, T, K_TRACKS, 2); out = np.full(n, np.inf)
                for i, s_ in enumerate(seqs):
                    th = np.cumsum([ACTIONS[int(a)][2] * 0.1 for a in s_]); tr = trajs[i]
                    dx = cv0[..., 0] - tr[:, None, 0]; dy = cv0[..., 1] - tr[:, None, 1]
                    c, sn = np.cos(-th)[:, None], np.sin(-th)[:, None]
                    cvk = np.stack([c * dx - sn * dy, sn * dx + c * dy], axis=-1) + res[i]
                    out[i] = np.where(present[None], np.linalg.norm(cvk, axis=-1) - rows0[None, :, 4], np.inf).min()
                return out
            rows = pred[..., 8:8 + K_TRACKS * TRACK_DIM].reshape(n, T, K_TRACKS, TRACK_DIM)
            d = np.linalg.norm(rows[..., 0:2], axis=-1) - np.clip(rows[..., 4], 0.05, 1.0)
            return np.where(present[None, None], d, np.inf).min(axis=(1, 2))
        dec_mean = np.minimum(stat, dyn_of(preds.mean(0)))
        dec_members = [np.minimum(stat, dyn_of(p)) for p in preds]
        clear = np.array([scorer.min_clearance(tr, st) for tr in trajs])
        true = {int(a): b["true"][str(a)] for a in PRIMS}
        rec = {"ep": b["ep"], "step": b["step"], "outcome": b["outcome"], "a_wm": b["a_wm"], "a_mpc": b["a_mpc"], "v0": v0,
               "n_tracks": int(present.sum()), "clear_analytic": clear.tolist(), "clear_decoded": dec_mean.tolist(),
               "clear_decoded_members": [c.tolist() for c in dec_members], "learned_risk": np.stack(risks).mean(0).tolist(),
               "true": true}
        out["states"].append(rec)
        print(f"  {i+1}/{len(branches)} ep{b['ep']} t{b['step']} tracks={int(present.sum())} true="
              f"{''.join('1' if true[a] else '0' for a in PRIMS)} "
              f"an-min={[round(float(clear[seqs[:,0]==a].min()),2) for a in PRIMS]} "
              f"dec-min={[round(float(dec_mean[seqs[:,0]==a].min()),2) for a in PRIMS]}", flush=True)
        json.dump(out, open(args.out, "w"))
    print("WEEK4 OFFLINE DONE", flush=True)


if __name__ == "__main__":
    main()
