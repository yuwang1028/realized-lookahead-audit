"""Experiment B — evaluation-protocol fidelity, native-hold arm (protocol in
PAPER_EVIDENCE). Re-branches the SAME decision states as Experiment A
(loaded from results/exp_a_<op>.json: chosen states, behaviour episodes,
planner choices) with the candidate held for the deployed replan interval
(OP3b: 1 step, OP4: 5 steps) instead of 20, continuation mu for the rest
of a FIXED 120-step window from the decision, under both continuations
(mu1 = analytic MPC, mu2 = hold-aware reactive). Outcomes per branch:
collided, success, steps, min margin, progress. The 2-s arm is Experiment
A itself; nothing there is recomputed.
Usage: xvfb-run -a ~/isaac-venv/bin/python exp_b_native.py --op 3 --src results/exp_a_op3b.json --out results/exp_b_op3b_native.json [--limit 20]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from ops import OPS
from collect_boundary import PRIMS
from exp_a_pilot import build_planners
from exp_a_formal import branch

WINDOW = 120


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, default=3); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="pilot: first N chosen states (by pre-registered order)")
    ap.add_argument("--ckpt-w4", default="../ckpt/iwm_op3b_w4"); ap.add_argument("--ckpt-bc", default="../ckpt/iwm_op3b_bc")
    args = ap.parse_args()
    op = OPS[args.op]; hold = int(op.replan_interval); post = WINDOW - hold
    from bridge import IsaacNavEnv
    A = json.load(open(args.src)); by_ep = {e["ep"]: e for e in A["episodes"]}
    chosen = A["chosen"][:args.limit] if args.limit else A["chosen"]
    env = IsaacNavEnv(op, seed=0); P = build_planners(op, args.ckpt_w4, args.ckpt_bc)
    mus = {"mpc": (P["mpc"], False), "reactive": (P["reactive"], True)}
    out = json.load(open(args.out)) if os.path.exists(args.out) else {"protocol": {**vars(args), "hold": hold, "post": post, "window": WINDOW}, "op": op.name, "base": []}
    done = {b["state_idx"] for b in out["base"]}
    for i, s in enumerate(chosen):
        if i in done: continue
        prefix = by_ep[s["ep"]]["actions"][:s["step"]]; t0 = time.time()
        rec = {"state_idx": i, "ep": s["ep"], "stratum": s["stratum"], "outcomes": {}}
        for mname, (mu, needs_obs) in mus.items():
            rec["outcomes"][mname] = {int(a): branch(env, s["seed"], prefix, a, mu, needs_obs, hold, post) for a in PRIMS}
        rec["sec"] = time.time() - t0; out["base"].append(rec); json.dump(out, open(args.out, "w"))
        q1 = "".join(str(1 - int(rec["outcomes"]["mpc"][a]["collided"])) if rec["outcomes"]["mpc"][a] else "?" for a in PRIMS)
        q2 = "".join(str(1 - int(rec["outcomes"]["reactive"][a]["collided"])) if rec["outcomes"]["reactive"][a] else "?" for a in PRIMS)
        print(f"  native {i+1}/{len(chosen)} ep{s['ep']} t{s['step']} {s['stratum']} hold={hold} Qmpc={q1} Qrea={q2} {rec['sec']/14:.1f}s/branch", flush=True)
    print("EXP B NATIVE DONE", flush=True)


if __name__ == "__main__":
    main()
