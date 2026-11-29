"""C3-B execution-order integrity check (registered 2026-11-20 18:30 UTC, before running).
Replays a few formal decision states and re-executes all 44 branches (2 holds x 2 continuations x
11 primitives) in a DIFFERENT order from the formal run (reversed, and a seeded shuffle), logging
every continuation action. Pass: every branch outcome equals the formal record exactly and the
continuation action sequences are identical between the two orders. Any mismatch = protocol defect.
Usage (A10): xvfb-run -a ~/isaac-venv/bin/python exp_c3_bank11_replay.py --op 4 --src results/exp_a_op4.json --states 12 57 101 150 --out results/c3_bank11_replay_op4.json
"""
import argparse, json, os, sys, time, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from ops import OPS
import bank11
from bank11 import PRIMS11
from replay_branch import run_prefix
from exp_a_formal import branch as _branch
from exp_a_pilot import planner_choices

WINDOW = 120


class LoggedMu:
    """Transparent proxy: forwards reset()/_last_action/act() and records every continuation action."""
    def __init__(self, mu):
        self.__dict__["mu"] = mu; self.__dict__["log"] = []
    def reset(self):
        if hasattr(self.mu, "reset"): self.mu.reset()
    @property
    def _last_action(self): return self.mu._last_action
    @_last_action.setter
    def _last_action(self, v): self.mu._last_action = v
    def act(self, st, obs=None):
        a = self.mu.act(st, obs) if obs is not None else self.mu.act(st)
        self.log.append(int(a)); return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, required=True); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--states", type=int, nargs="+", required=True); ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--rec-h", type=int, default=20); ap.add_argument("--post-h", type=int, default=100)
    args = ap.parse_args()
    op = OPS[args.op]; hold = int(op.replan_interval); post_native = WINDOW - hold
    bank11.install()
    from bridge import IsaacNavEnv
    from drwm.state import build_state
    A = json.load(open(args.src)); by_ep = {e["ep"]: e for e in A["episodes"]}
    env = IsaacNavEnv(op, seed=0)
    P11 = bank11.build_analytic(op, PRIMS11)
    mus = {"mpc": (P11["mpc"], False), "reactive": (P11["reactive"], True)}
    holds = {"2s": (args.rec_h, args.post_h), "native": (hold, post_native)}
    formal_order = [(h, m, a) for h in holds for m in mus for a in PRIMS11]
    orders = {"reversed": list(reversed(formal_order)), "shuffled": random.Random(args.seed).sample(formal_order, len(formal_order))}
    out = {"protocol": {**vars(args), "orders": {k: v for k, v in orders.items()}}, "op": op.name, "states": []}
    for i in args.states:
        s = A["chosen"][i]; prefix = by_ep[s["ep"]]["actions"][:s["step"]]
        rec = {"state_idx": i, "ep": s["ep"], "step": s["step"], "runs": {}}
        for oname, order in orders.items():
            obs, tracker, ended, info = run_prefix(env, s["seed"], prefix)
            assert not ended
            st = build_state(obs, tracker); t0 = time.time()
            run = {"choices": planner_choices(P11, st, obs), "branches": {}}
            for (h, m, a) in order:
                rh, ph = holds[h]; mu, needs_obs = mus[m]; lm = LoggedMu(mu); lm.reset()
                o = _branch(env, s["seed"], prefix, a, lm, needs_obs, rh, ph)
                run["branches"][f"{h}/{m}/{a}"] = {"outcome": o, "actions": lm.log}
            run["sec"] = time.time() - t0; rec["runs"][oname] = run
            print(f"  state {i} order {oname} done {run['sec']/44:.1f}s/branch choices={run['choices']}", flush=True)
        out["states"].append(rec); json.dump(out, open(args.out, "w"))
    print("C3-B REPLAY DONE", flush=True)


if __name__ == "__main__":
    main()
