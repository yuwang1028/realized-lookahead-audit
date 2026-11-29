"""Experiment C3-B branches (registered 2026-11-20): the SAME Experiment A decision states,
11 candidate primitives, two continuations (mu1 = 11-bank MPC, mu2 = hold-aware reactive),
two holds (20-step + 100 continuation; native = replan interval inside a 120-step window).
Planner choices recomputed with the 11-bank planners. Resumable per state.
Usage (A10): xvfb-run -a ~/isaac-venv/bin/python exp_c3_bank11_branch.py --op 4 --src results/exp_a_op4.json --out results/c3_bank11_op4.json [--limit 3 --precheck]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from ops import OPS
import bank11
from bank11 import PRIMS7, PRIMS11
from replay_branch import run_prefix
from exp_a_formal import branch as _branch
from exp_a_pilot import planner_choices


def branch(env, seed, prefix, prim, mu, needs_obs, rh, ph):
    """Amendment A2: the continuation policy starts every branch with no committed rotation direction."""
    if hasattr(mu, "reset"):
        mu.reset()
    return _branch(env, seed, prefix, prim, mu, needs_obs, rh, ph)

WINDOW = 120


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, required=True); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--precheck", action="store_true", help="also run the 7-bank regression on the same states")
    ap.add_argument("--rec-h", type=int, default=20); ap.add_argument("--post-h", type=int, default=100)
    args = ap.parse_args()
    op = OPS[args.op]; hold = int(op.replan_interval); post_native = WINDOW - hold
    bank11.install()
    from bridge import IsaacNavEnv
    from drwm.state import build_state
    A = json.load(open(args.src)); by_ep = {e["ep"]: e for e in A["episodes"]}
    chosen = A["chosen"][:args.limit] if args.limit else A["chosen"]
    exp_a_choices = {b["state_idx"]: b["choices"] for b in A["base"] if not b.get("skipped")}
    env = IsaacNavEnv(op, seed=0)
    P11 = bank11.build_analytic(op, PRIMS11); P7 = bank11.build_analytic(op, PRIMS7) if args.precheck else None
    mus = {"mpc": (P11["mpc"], False), "reactive": (P11["reactive"], True)}
    out = json.load(open(args.out)) if os.path.exists(args.out) else {
        "protocol": {**vars(args), "prims": PRIMS11, "extra": {str(k): v for k, v in bank11.EXTRA.items()}, "hold_native": hold, "post_native": post_native, "window": WINDOW},
        "op": op.name, "base": []}
    done = {b["state_idx"] for b in out["base"]}
    for i, s in enumerate(chosen):
        if i in done: continue
        prefix = by_ep[s["ep"]]["actions"][:s["step"]]
        obs, tracker, ended, info = run_prefix(env, s["seed"], prefix)
        if ended:
            out["base"].append({"state_idx": i, "skipped": True}); json.dump(out, open(args.out, "w")); continue
        st = build_state(obs, tracker); t0 = time.time()
        carry = int(P11["reactive"].act(st, obs)) if P11["reactive"]._rot_dir is not None else None  # carry-over choice (audit only)
        rec = {"state_idx": i, "ep": s["ep"], "stratum": s["stratum"], "choices": planner_choices(P11, st, obs), "v0": float(st["vec"][3]),
               "reactive_choice_carry": carry, "vec": [float(x) for x in st["vec"][:8]], "outcomes": {}}
        if P7 is not None:
            rec["choices_7bank"] = planner_choices(P7, st, obs); rec["choices_exp_a"] = exp_a_choices.get(i)
        for hname, (rh, ph) in {"2s": (args.rec_h, args.post_h), "native": (hold, post_native)}.items():
            rec["outcomes"][hname] = {}
            for mname, (mu, needs_obs) in mus.items():
                rec["outcomes"][hname][mname] = {int(a): branch(env, s["seed"], prefix, a, mu, needs_obs, rh, ph) for a in PRIMS11}
        rec["sec"] = time.time() - t0; out["base"].append(rec); json.dump(out, open(args.out, "w"))
        q = {h: "".join(str(1 - int(rec["outcomes"][h]["mpc"][a]["collided"])) if rec["outcomes"][h]["mpc"][a] else "?" for a in PRIMS11) for h in ("2s", "native")}
        print(f"  state {i+1}/{len(chosen)} ep{s['ep']} t{s['step']} {s['stratum']} Q2s={q['2s']} Qnat={q['native']} choices={rec['choices']} {rec['sec']/44:.1f}s/branch", flush=True)
    print("C3-B BRANCH DONE", flush=True)


if __name__ == "__main__":
    main()
