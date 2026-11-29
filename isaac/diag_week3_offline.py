"""Week-3 Step 1 — offline candidate-level risk diagnosis on the Phase A
true branches (pre-registered in PAPER_EVIDENCE).

For each of the 98 Phase A states (learner-visited, reconstructed by
deterministic replay of the recorded action prefix) this script records,
without any training:
  * learned ensemble risk for all 48 two-phase candidates (per member and
    mean; max-over-horizon sigmoid, exactly what the selector consumes)
  * analytic GeometricScorer running-min clearance and ramp risk for the
    same 48 candidates
  * the 7 TRUE per-primitive recoverability labels from Phase A
Statistics (episode-clustered) are computed locally by
scripts/diag_week3_offline_analyze.py. Usage on the Isaac instance:
  xvfb-run -a ~/isaac-venv/bin/python diag_week3_offline.py --op 3 \
     --episodes-file results/phaseA/episodes.json --branches-file results/phaseA/branches.json
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch

from ops import OPS
from replay_branch import run_prefix, PRIMS

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, default=3)
    ap.add_argument("--ckpt-dir", type=str, default="../ckpt/iwm_op3b_bc")
    ap.add_argument("--episodes-file", type=str, default="results/phaseA/episodes.json")
    ap.add_argument("--branches-file", type=str, default="results/phaseA/branches.json")
    ap.add_argument("--out", type=str, default="results/diag_week3_offline.json")
    args = ap.parse_args()
    op = OPS[args.op]
    from bridge import IsaacNavEnv
    from drwm.controller import GeometricScorer, candidate_sequences, REOBSERVE
    from drwm.state import build_state
    from drwm.train import load_checkpoint

    episodes = {e["ep"]: e for e in json.load(open(args.episodes_file))}
    branches = json.load(open(args.branches_file))
    members = [load_checkpoint(p, device=DEV) for p in
               sorted(glob.glob(os.path.join(args.ckpt_dir, "iwm_state_s*.pt")))]
    members = [m.eval() for m in members]
    scorer = GeometricScorer(robot_radius=0.30, accel=1.0, brake=float(op.brake_limit),
                             speed_scale=op.speed_cap)
    seqs, _ = candidate_sequences(25)
    seqs = seqs[seqs[:, 0] != REOBSERVE]
    seqs_t = torch.as_tensor(seqs, device=DEV)
    hard, soft = 0.38, 0.70
    env = IsaacNavEnv(op, seed=0)

    out = {"members": len(members), "seqs": seqs.tolist(), "states": []}
    for i, b in enumerate(branches):
        prefix = episodes[b["ep"]]["actions"][:b["step"]]
        obs, tracker, done, info = run_prefix(env, b["seed"], prefix)
        if done:
            print(f"  state {i}: prefix ended early, skipped", flush=True); continue
        st = build_state(obs, tracker); v0 = float(st["vec"][3])
        vec = torch.as_tensor(st["vec"], device=DEV).unsqueeze(0)
        grid = torch.as_tensor(st["grid"], device=DEV).unsqueeze(0)
        per_member, geo_member = [], []
        with torch.no_grad():
            for m in members:
                o = m.rollout(m.encode(vec, grid).repeat(len(seqs), 1), seqs_t, decode=False, with_geo=True)
                per_member.append(torch.sigmoid(o["risk"]).max(dim=1).values.cpu().numpy())
                geo_member.append(torch.sigmoid(o["geo"]).max(dim=1).values.cpu().numpy())
        per_member = np.stack(per_member)                       # (M, 48)
        geo_member = np.stack(geo_member)
        clear = np.array([scorer.min_clearance(scorer.rollout_pose(s, v0=v0), st) for s in seqs])
        ramp = np.where(clear < hard, 1.0, np.clip((soft - clear) / (soft - hard), 0, 1))
        true = {int(a): b["true"][str(a)] for a in PRIMS}
        rec = {"ep": b["ep"], "step": b["step"], "outcome": b["outcome"], "a_wm": b["a_wm"],
               "a_mpc": b["a_mpc"], "p_int": b["p_int"], "v0": v0,
               "learned_members": per_member.tolist(), "learned": per_member.mean(0).tolist(),
               "geo_members": geo_member.tolist(), "geo": geo_member.mean(0).tolist(),
               "vec": [float(x) for x in st["vec"]], "grid": np.asarray(st["grid"], dtype=np.float32).round(3).tolist(),
               "clear": clear.tolist(), "analytic": ramp.tolist(), "true": true}
        out["states"].append(rec)
        lm = per_member.mean(0)
        print(f"  {i+1}/{len(branches)} ep{b['ep']} t{b['step']} true="
              f"{''.join('1' if true[a] else '0' for a in PRIMS)} "
              f"learned-min-by-prim={[round(float(lm[seqs[:,0]==a].min()),2) for a in PRIMS]} "
              f"analytic-min={[round(float(ramp[seqs[:,0]==a].min()),2) for a in PRIMS]}", flush=True)
        json.dump(out, open(args.out, "w"))
    print("OFFLINE DONE", flush=True)


if __name__ == "__main__":
    main()
