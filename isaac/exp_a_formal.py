"""Experiment A — FORMAL run (protocol registered in PAPER_EVIDENCE 2026-11-10).

Decision-level counterfactual evaluation at stratified decision states from
fresh behaviour episodes: for every state, every primitive is branched in
the real physics (hold REC_H steps, then a fixed continuation policy for
POST_H steps) under TWO continuations (mu1 = analytic MPC, mu2 = hold-aware
reactive); every planner's choice at the state is recorded. Outcomes per
branch: collided, reached goal, steps, running-min safety margin, goal
progress. Delay extension: on states with candidate spread under mu1 (cap
50), the behaviour trajectory's recorded actions are executed for 1 and 2
replan periods, all planners re-decide at the delayed state and the bank is
re-branched under mu1 from that point.
Usage (A10): xvfb-run -a ~/isaac-venv/bin/python exp_a_formal.py --op 3 --out results/exp_a_op3b.json
"""
import argparse, glob, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
from ops import OPS
from replay_branch import run_prefix
from collect_boundary import PRIMS
from exp_a_pilot import build_planners, planner_choices, _margin

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def hazard_margin(vec):
    """Distance from the robot to the nearest TRACKED hazard (m), or None if no hazard is tracked."""
    from drwm.state import K_TRACKS, TRACK_DIM
    ds = []
    for k in range(K_TRACKS):
        row = vec[8 + k * TRACK_DIM: 8 + (k + 1) * TRACK_DIM]
        if np.any(row):
            ds.append(float(np.linalg.norm(row[:2]) - row[4]))
    return min(ds) if ds else None


def stratum_of(vec):
    hm = hazard_margin(vec)
    return ("S0" if hm is None else "S1" if hm >= 1.0 else "S2"), hm


def branch(env, seed, prefix, prim, mu, mu_needs_obs, rec_h, post_h):
    """Replay prefix, hold prim rec_h steps, continue with mu for post_h steps."""
    from drwm.state import build_state
    obs, tracker, done, info = run_prefix(env, seed, prefix)
    if done:
        return None
    st0 = build_state(obs, tracker); g0 = float(st0["vec"][0]) * 10.0
    collided = success = False; steps = 0; margin = float("inf"); g_end = g0
    for _ in range(rec_h):
        obs, _r, done, info = env.step(int(prim)); tracker.update(obs["detections"]); steps += 1
        st = build_state(obs, tracker); margin = min(margin, _margin(st)); g_end = float(st["vec"][0]) * 10.0
        if done:
            collided = bool(info["collision"]); success = bool(info["success"]); break
    if not done:
        if hasattr(mu, "_last_action"):
            mu._last_action = None
        for _ in range(post_h):
            st = build_state(obs, tracker)
            a = mu.act(st, obs) if mu_needs_obs else mu.act(st)
            obs, _r, done, info = env.step(int(a)); tracker.update(obs["detections"]); steps += 1
            st = build_state(obs, tracker); margin = min(margin, _margin(st)); g_end = float(st["vec"][0]) * 10.0
            if done:
                collided = bool(info["collision"]); success = bool(info["success"]); break
    return {"collided": collided, "success": success, "steps": steps, "min_margin": None if not np.isfinite(margin) else round(margin, 3),
            "progress": round(g0 - g_end, 3) if not success else round(g0, 3)}


def branch_bank(env, s, prefix, mus, rec_h, post_h):
    out = {}
    for mname, (mu, needs_obs) in mus.items():
        out[mname] = {int(a): branch(env, s["seed"], prefix, a, mu, needs_obs, rec_h, post_h) for a in PRIMS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, default=3)
    ap.add_argument("--seed-base", type=int, default=5_000_100); ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--eps", type=float, default=0.10); ap.add_argument("--log-every", type=int, default=4)
    ap.add_argument("--n-states", type=int, default=200); ap.add_argument("--per-episode", type=int, default=4)
    ap.add_argument("--rec-h", type=int, default=20); ap.add_argument("--post-h", type=int, default=100)
    ap.add_argument("--delay-cap", type=int, default=50); ap.add_argument("--delays", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--ckpt-w4", default="../ckpt/iwm_op3b_w4"); ap.add_argument("--ckpt-bc", default="../ckpt/iwm_op3b_bc")
    ap.add_argument("--out", default="results/exp_a_formal.json")
    args = ap.parse_args()
    op = OPS[args.op]
    from bridge import IsaacNavEnv
    from drwm.state import ObstacleTracker, build_state
    env = IsaacNavEnv(op, seed=0)
    P = build_planners(op, args.ckpt_w4, args.ckpt_bc)
    mus = {"mpc": (P["mpc"], False), "reactive": (P["reactive"], True)}
    rng = np.random.default_rng(args.op)
    out = {"protocol": vars(args), "op": op.name, "episodes": [], "pool": [], "chosen": [], "base": [], "delay": []}
    if os.path.exists(args.out):
        out = json.load(open(args.out)); print("resuming", args.out, flush=True)

    # ---- phase 1: behaviour episodes
    if not out["episodes"]:
        mpc = P["mpc"]
        for ep in range(args.episodes):
            seed = args.seed_base + ep; obs = env.reset(seed=seed); tracker = ObstacleTracker(dt=0.1); tracker.update(obs["detections"])
            mpc._last_action = None; actions = []; logged = []; done = False; step = 0; action = 4
            while not done:
                st = build_state(obs, tracker)
                if step % op.replan_interval == 0:
                    action = int(rng.choice(PRIMS)) if rng.random() < args.eps else int(mpc.act(st))
                if step % args.log_every == 0:
                    strat, hm = stratum_of(st["vec"]); logged.append({"step": step, "stratum": strat, "hazard_margin": hm, "margin": round(_margin(st), 3)})
                obs, _r, done, info = env.step(action); tracker.update(obs["detections"]); actions.append(action); step += 1
            out["episodes"].append({"ep": ep, "seed": seed, "actions": actions, "outcome": "collision" if info["collision"] else "success" if info["success"] else "timeout", "steps": step})
            for l in logged:
                if l["step"] < step - args.rec_h - max(args.delays) * op.replan_interval:
                    out["pool"].append({"ep": ep, "seed": seed, **l})
            print(f"behaviour ep {ep}: {out['episodes'][-1]['outcome']} {step} steps", flush=True)
        json.dump(out, open(args.out, "w"))
    # ---- phase 2: stratified sample, max per-episode cap, shortfall from the largest pool
    if not out["chosen"]:
        strata = ["S0", "S1", "S2"]; target = {s: args.n_states // 3 for s in strata}; target["S0"] += args.n_states - 3 * (args.n_states // 3)
        per_ep = {}; chosen = []
        pools = {s: [p for p in out["pool"] if p["stratum"] == s] for s in strata}
        for s in strata:
            rng.shuffle(pools[s])
        def draw(s, n):
            k = 0
            for p in pools[s]:
                if k >= n: break
                if per_ep.get(p["ep"], 0) >= args.per_episode or p in chosen: continue
                chosen.append(p); per_ep[p["ep"]] = per_ep.get(p["ep"], 0) + 1; k += 1
            return k
        got = {s: draw(s, target[s]) for s in strata}
        short = args.n_states - len(chosen)
        if short > 0:
            largest = max(strata, key=lambda s: len(pools[s])); extra = draw(largest, short); got[largest] += extra
        out["chosen"] = chosen; out["sampling"] = {"pool_sizes": {s: len(pools[s]) for s in strata}, "got": got, "episodes_used": len(per_ep)}
        print("sampling", out["sampling"], flush=True); json.dump(out, open(args.out, "w"))
    chosen = out["chosen"]; by_ep = {e["ep"]: e for e in out["episodes"]}
    # ---- phase 3: base branches under both continuations + planner choices
    done_idx = {b["state_idx"] for b in out["base"]}
    for i, s in enumerate(chosen):
        if i in done_idx: continue
        prefix = by_ep[s["ep"]]["actions"][:s["step"]]
        obs, tracker, done, info = run_prefix(env, s["seed"], prefix)
        if done:
            out["base"].append({"state_idx": i, "skipped": True}); continue
        st = build_state(obs, tracker); t0 = time.time()
        rec = {"state_idx": i, "ep": s["ep"], "stratum": s["stratum"], "choices": planner_choices(P, st, obs), "v0": float(st["vec"][3]),
               "vec": [float(x) for x in st["vec"]], "outcomes": branch_bank(env, s, prefix, mus, args.rec_h, args.post_h)}
        rec["sec"] = time.time() - t0; out["base"].append(rec); json.dump(out, open(args.out, "w"))
        q1 = "".join(str(1 - int(rec["outcomes"]["mpc"][a]["collided"])) if rec["outcomes"]["mpc"][a] else "?" for a in PRIMS)
        q2 = "".join(str(1 - int(rec["outcomes"]["reactive"][a]["collided"])) if rec["outcomes"]["reactive"][a] else "?" for a in PRIMS)
        print(f"  base {i+1}/{len(chosen)} ep{s['ep']} t{s['step']} {s['stratum']} Qmpc={q1} Qrea={q2} choices={rec['choices']} {rec['sec']/14:.1f}s/branch", flush=True)
    # ---- phase 4: delay extension on spread states under mu1 (cap), common recorded actions, common time origin
    if not out["delay"]:
        spread = [b for b in out["base"] if not b.get("skipped") and len({(1 - int(r["collided"])) for r in b["outcomes"]["mpc"].values() if r}) > 1]
        rng2 = np.random.default_rng(100 + args.op); pick = [spread[i] for i in rng2.permutation(len(spread))[:args.delay_cap]]
        out["delay_selection"] = {"n_spread": len(spread), "n_selected": len(pick)}; print("delay selection", out["delay_selection"], flush=True)
        out["delay"] = [{"state_idx": b["state_idx"], "runs": {}} for b in pick]; json.dump(out, open(args.out, "w"))
    for d_rec in out["delay"]:
        s = chosen[d_rec["state_idx"]]; ep = by_ep[s["ep"]]
        for d in args.delays:
            if str(d) in d_rec["runs"]: continue
            k = d * op.replan_interval; prefix = ep["actions"][:s["step"] + k]
            obs, tracker, done, info = run_prefix(env, s["seed"], prefix)
            if done:
                d_rec["runs"][str(d)] = {"ended": True}; continue
            st = build_state(obs, tracker); strat, hm = stratum_of(st["vec"])
            d_rec["runs"][str(d)] = {"delay_steps": k, "executed": ep["actions"][s["step"]: s["step"] + k], "stratum_after": strat, "hazard_margin_after": hm,
                                    "choices": planner_choices(P, st, obs), "outcomes": {int(a): branch(env, s["seed"], prefix, a, P["mpc"], False, args.rec_h, args.post_h) for a in PRIMS}}
            q = "".join(str(1 - int(r["collided"])) if r else "?" for r in d_rec["runs"][str(d)]["outcomes"].values())
            print(f"  delay state {d_rec['state_idx']} d={d} ({k} steps) Qmpc={q}", flush=True)
            json.dump(out, open(args.out, "w"))
    print("EXP A FORMAL DONE", flush=True)


if __name__ == "__main__":
    main()
