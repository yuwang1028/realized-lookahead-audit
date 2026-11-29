"""Experiment C3-B closed-loop reference (registered 2026-11-20): OP4, four analytic planners
with the 11-primitive bank, 100 episodes, seeds 1e6+0..99 (the original audit seeds).
Usage: xvfb-run -a ~/isaac-venv/bin/python exp_c3_bank11_cl.py --op 4 --episodes 100 --out results/c3_bank11_cl_op4.json [--planners mpc,reactive]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from ops import OPS
import bank11
from bank11 import PRIMS11
from run_validation import run, calibrate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, default=4); ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1_000_000); ap.add_argument("--out", required=True)
    ap.add_argument("--planners", default="mpc,dwa,vo,reactive")
    args = ap.parse_args()
    op = OPS[args.op]; bank11.install()
    from bridge import IsaacNavEnv
    env = IsaacNavEnv(op, seed=0)
    v_max, a_meas = calibrate(env)
    P = bank11.build_analytic(op, PRIMS11)
    out = json.load(open(args.out)) if os.path.exists(args.out) else {"protocol": {**vars(args), "prims": PRIMS11, "v_max": v_max, "a_brake_measured": a_meas, "a_brake": float(op.brake_limit)}, "op": op.name, "cells": {}}
    for name in args.planners.split(","):
        if name in out["cells"]: continue
        t0 = time.time(); r = run(env, op, P[name], name == "reactive", args.episodes, seed=args.seed)
        r["wall_s"] = time.time() - t0; out["cells"][name] = r; json.dump(out, open(args.out, "w"))
        print(f"{name}: success {r['success']:.2f} {r['ci']} coll {r['collision']:.2f} tout {r['timeout']:.2f} ({r['wall_s']/args.episodes:.0f} s/ep)", flush=True)
    print("C3-B CL DONE", flush=True)


if __name__ == "__main__":
    main()
