"""Experiment C1 — registered mechanism audit (PAPER_EVIDENCE 2026-11-17/19): the residual-off planner R0 at the
Experiment A decision states. Replays each stored prefix, rebuilds the state, records R0's choice (alpha=0, same
Week-4b checkpoint as Exp A's "rd") and re-records rd's choice as a replay regression check. Scoring against the
stored true-branch outcomes is done offline (scripts/c1_audit_score.py). No new branches are run.
Usage (A10): OMNI_KIT_ACCEPT_EULA=YES xvfb-run -a ~/isaac-venv/bin/python c1_audit_r0.py --op 3 --src results/exp_a_op3b.json --out results/c1_audit_r0_op3b.json"""
import argparse, glob, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src")); sys.path.insert(0, os.path.dirname(__file__))
import torch
from ops import OPS
from replay_branch import run_prefix
from drwm.train import load_checkpoint
from drwm.state import build_state
from diag_week4 import ResidualGeometryController
ap = argparse.ArgumentParser(); ap.add_argument("--op", type=int, default=3); ap.add_argument("--src", default="results/exp_a_op3b.json")
ap.add_argument("--out", default="results/c1_audit_r0_op3b.json"); ap.add_argument("--ckpt", default="../ckpt/iwm_op3b_w4"); args = ap.parse_args()
op = OPS[args.op]; A = json.load(open(args.src)); by_ep = {e["ep"]: e for e in A["episodes"]}
from bridge import IsaacNavEnv
env = IsaacNavEnv(op, seed=0)
mem = [load_checkpoint(p, device="cuda") for p in sorted(glob.glob(os.path.join(args.ckpt, "iwm_state_s*.pt")))]
rd = ResidualGeometryController(mem, op, device="cuda"); r0 = ResidualGeometryController(mem, op, device="cuda"); r0.alpha = 0.0
out = json.load(open(args.out)) if os.path.exists(args.out) else {"src": args.src, "ckpt": args.ckpt, "rows": []}
done = {r["state_idx"] for r in out["rows"]}
for b in A["base"]:
    if b.get("skipped") or b["state_idx"] in done: continue
    s = A["chosen"][b["state_idx"]]; prefix = by_ep[s["ep"]]["actions"][:s["step"]]
    obs, tracker, dn, info = run_prefix(env, s["seed"], prefix)
    if dn: out["rows"].append({"state_idx": b["state_idx"], "skipped": True}); continue
    st = build_state(obs, tracker)
    for c in (rd, r0): c.reset(); c._last = None
    row = {"state_idx": b["state_idx"], "ep": b["ep"], "rd_recorded": b["choices"]["rd"], "rd_now": int(rd.act(st)), "r0": int(r0.act(st)),
           "vec_match": max(abs(float(x) - float(y)) for x, y in zip(st["vec"], b["vec"]))}
    out["rows"].append(row); json.dump(out, open(args.out, "w"))
    print(f"  {len(out['rows'])}/{len(A['base'])} idx{b['state_idx']} rd_rec={row['rd_recorded']} rd_now={row['rd_now']} r0={row['r0']} dvec={row['vec_match']:.2e}", flush=True)
print("AUDIT DONE", len(out["rows"]))
