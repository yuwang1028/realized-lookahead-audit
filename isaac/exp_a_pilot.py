"""Experiment A — PILOT (protocol registered in PAPER_EVIDENCE 2026-11-10).

Decision-level counterfactual evaluation: at stratified-sampled decision
states from fresh behaviour episodes, branch every primitive in the real
physics (hold REC_H steps, then a fixed continuation policy mu for POST_H
steps) and record the true outcome; record every planner's choice at the
same state so action regret can be computed offline. The pilot measures
determinism, cost per branch and candidate-outcome spread to size the formal
run; its numbers are not findings.
Usage (A10): xvfb-run -a ~/isaac-venv/bin/python exp_a_pilot.py --op 3
"""
import argparse, glob, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
from ops import OPS
from replay_branch import run_prefix
from collect_boundary import PRIMS

DEV = "cuda" if torch.cuda.is_available() else "cpu"
LATE = 32


def build_planners(op, ckpt_w4, ckpt_bc):
    from drwm.controller import MPCController, VOController, DWAController
    from drwm.baselines import ReactiveController
    from drwm.train import load_checkpoint
    from diag_week4 import ResidualGeometryController
    from diag_week2 import RepairedWMController
    a_brake = float(op.brake_limit); hold_rt = 0.15 + op.replan_interval * 0.1
    P = {
        "mpc": MPCController(horizon=25, brake=a_brake, accel=1.0, robot_radius=0.30, speed_scale=op.speed_cap),
        "vo": VOController(brake=a_brake, accel=1.0, robot_radius=0.30, speed_scale=op.speed_cap),
        "dwa": DWAController(brake=a_brake, accel=1.0, robot_radius=0.30, speed_scale=op.speed_cap),
        "reactive": ReactiveController(brake=a_brake, robot_radius=0.45, react_time=hold_rt),
    }
    w4 = [load_checkpoint(p, device=DEV) for p in sorted(glob.glob(os.path.join(ckpt_w4, "iwm_state_s*.pt")))]
    bc = [load_checkpoint(p, device=DEV) for p in sorted(glob.glob(os.path.join(ckpt_bc, "iwm_state_s*.pt")))]
    P["rd"] = ResidualGeometryController(w4, op, device=DEV)
    P["riskhead"] = RepairedWMController(bc, selector="S2", device=DEV)
    return P


def planner_choices(P, state, obs):
    out = {}
    for name, c in P.items():
        if hasattr(c, "reset"):
            c.reset()
        if hasattr(c, "_last_action"):
            c._last_action = None
        try:
            out[name] = int(c.act(state, obs))
        except TypeError:
            out[name] = int(c.act(state))
    return out


_SC = None
def _margin(st):
    """Fixed-horizon safety margin proxy: distance from the robot (origin) to the nearest scan point or tracked hazard (metres)."""
    global _SC
    if _SC is None:
        from drwm.controller import GeometricScorer; _SC = GeometricScorer()
    return float(_SC.min_clearance(np.zeros((1, 2)), st))


def branch_once(env, seed, prefix, prim, mu, mu_needs_obs, rec_h, post_h):
    """Replay prefix, hold `prim` rec_h steps, continue with mu for post_h steps. Returns outcome dict
    with the running-minimum safety margin over the whole window (auxiliary metric, defined before any formal run)."""
    from drwm.state import build_state
    obs, tracker, done, info = run_prefix(env, seed, prefix)
    if done:
        return None
    collided = False; success = False; steps = 0; margin = float("inf")
    for _ in range(rec_h):
        obs, _r, done, info = env.step(int(prim)); tracker.update(obs["detections"]); steps += 1
        margin = min(margin, _margin(build_state(obs, tracker)))
        if done:
            collided = bool(info["collision"]); success = bool(info["success"]); break
    if not done:
        if hasattr(mu, "_last_action"):
            mu._last_action = None
        for _ in range(post_h):
            st = build_state(obs, tracker)
            a = mu.act(st, obs) if mu_needs_obs else mu.act(st)
            obs, _r, done, info = env.step(int(a)); tracker.update(obs["detections"]); steps += 1
            margin = min(margin, _margin(build_state(obs, tracker)))
            if done:
                collided = bool(info["collision"]); success = bool(info["success"]); break
    pose = [float(x) for x in np.asarray(obs["pose"]).ravel()[:3]]
    return {"collided": collided, "success": success, "steps": steps, "done": bool(done), "pose": pose,
            "min_margin": None if not np.isfinite(margin) else round(margin, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, default=3)
    ap.add_argument("--seed-base", type=int, default=5_000_000)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--eps", type=float, default=0.10)
    ap.add_argument("--log-every", type=int, default=4)
    ap.add_argument("--per-stratum", type=int, default=6)
    ap.add_argument("--rec-h", type=int, default=20); ap.add_argument("--post-h", type=int, default=100)
    ap.add_argument("--n-determinism", type=int, default=6); ap.add_argument("--n-mu-states", type=int, default=6)
    ap.add_argument("--ckpt-w4", default="../ckpt/iwm_op3b_w4"); ap.add_argument("--ckpt-bc", default="../ckpt/iwm_op3b_bc")
    ap.add_argument("--out", default="results/exp_a_pilot.json")
    args = ap.parse_args()
    op = OPS[args.op]
    from bridge import IsaacNavEnv
    from drwm.state import ObstacleTracker, build_state, K_TRACKS, TRACK_DIM
    env = IsaacNavEnv(op, seed=0)
    P = build_planners(op, args.ckpt_w4, args.ckpt_bc)
    rng = np.random.default_rng(0)
    out = {"protocol": vars(args), "episodes": [], "states": [], "branches": [], "determinism": [], "mu_reactive": []}

    # ---- phase 1: behaviour episodes (analytic MPC + epsilon exploration), log candidate states
    mpc = P["mpc"]
    for ep in range(args.episodes):
        seed = args.seed_base + ep; obs = env.reset(seed=seed); tracker = ObstacleTracker(dt=0.1); tracker.update(obs["detections"])
        mpc._last_action = None; actions = []; logged = []; done = False; step = 0; action = 4
        while not done:
            st = build_state(obs, tracker)
            if step % op.replan_interval == 0:
                action = int(rng.choice(PRIMS)) if rng.random() < args.eps else int(mpc.act(st))
            if step % args.log_every == 0:
                hz = bool(any(np.any(st["vec"][8 + k * TRACK_DIM: 8 + (k + 1) * TRACK_DIM]) for k in range(K_TRACKS)))
                logged.append({"step": step, "hazard": hz})
            obs, _r, done, info = env.step(action); tracker.update(obs["detections"]); actions.append(action); step += 1
        out["episodes"].append({"ep": ep, "seed": seed, "actions": actions, "outcome": "collision" if info["collision"] else "success" if info["success"] else "timeout", "steps": step})
        for l in logged:
            if l["step"] < step - args.rec_h:      # leave room to hold the primitive inside the episode
                out["states"].append({"ep": ep, "seed": seed, **l})
        print(f"behaviour ep {ep}: {out['episodes'][-1]['outcome']} {step} steps, {len(logged)} logged", flush=True)
    # ---- phase 2: stratified sample
    chosen = []
    for hz in (True, False):
        for late in (False, True):
            pool = [s for s in out["states"] if s["hazard"] == hz and (s["step"] > LATE) == late]
            take = min(args.per_stratum, len(pool)); idx = rng.choice(len(pool), take, replace=False) if take else []
            for i in idx:
                chosen.append({**pool[int(i)], "stratum": f"hz{int(hz)}_late{int(late)}"})
            print(f"stratum hazard={hz} late={late}: pool {len(pool)} -> {take}", flush=True)
    out["chosen"] = chosen; json.dump(out, open(args.out, "w"))
    # ---- phase 3: branches with mu = analytic MPC, planner choices at the state
    by_ep = {e["ep"]: e for e in out["episodes"]}
    for i, s in enumerate(chosen):
        prefix = by_ep[s["ep"]]["actions"][:s["step"]]
        obs, tracker, done, info = run_prefix(env, s["seed"], prefix)
        if done:
            print(f"  state {i}: prefix ended early; skipped", flush=True); continue
        st = build_state(obs, tracker); s["choices"] = planner_choices(P, st, obs); s["v0"] = float(st["vec"][3])
        s["vec"] = [float(x) for x in st["vec"]]
        rec = {"state_idx": i, "outcomes": {}, "sec_per_branch": []}
        for prim in PRIMS:
            t0 = time.time(); r = branch_once(env, s["seed"], prefix, prim, mpc, False, args.rec_h, args.post_h)
            rec["outcomes"][int(prim)] = r; rec["sec_per_branch"].append(time.time() - t0)
        out["branches"].append(rec)
        q = {a: (None if r is None else 1 - int(r["collided"])) for a, r in rec["outcomes"].items()}
        print(f"  state {i+1}/{len(chosen)} ep{s['ep']} t{s['step']} {s['stratum']} Q={''.join(str(q[a]) if q[a] is not None else '?' for a in PRIMS)} "
              f"choices={s['choices']} {np.mean(rec['sec_per_branch']):.0f}s/branch", flush=True)
        json.dump(out, open(args.out, "w"))
    # ---- phase 4: determinism check (re-run random (state, prim) pairs)
    pairs = [(int(rng.integers(len(chosen))), int(rng.choice(PRIMS))) for _ in range(args.n_determinism)]
    for si, prim in pairs:
        s = chosen[si]; prefix = by_ep[s["ep"]]["actions"][:s["step"]]
        r2 = branch_once(env, s["seed"], prefix, prim, mpc, False, args.rec_h, args.post_h)
        r1 = out["branches"][si]["outcomes"][prim] if si < len(out["branches"]) else None
        same = (r1 is not None and r2 is not None and r1["collided"] == r2["collided"] and r1["success"] == r2["success"] and r1["steps"] == r2["steps"]
                and float(np.max(np.abs(np.array(r1["pose"]) - np.array(r2["pose"])))) < 0.02)
        out["determinism"].append({"state_idx": si, "prim": prim, "same": bool(same), "r1": r1, "r2": r2})
        print(f"  determinism state {si} prim {prim}: {'SAME' if same else 'DIFFERENT'}", flush=True)
    json.dump(out, open(args.out, "w"))
    # ---- phase 5: mu-robustness with the reactive continuation on a subset of states
    rea = P["reactive"]
    for si in range(min(args.n_mu_states, len(chosen))):
        s = chosen[si]; prefix = by_ep[s["ep"]]["actions"][:s["step"]]; rec = {"state_idx": si, "outcomes": {}}
        for prim in PRIMS:
            rec["outcomes"][int(prim)] = branch_once(env, s["seed"], prefix, prim, rea, True, args.rec_h, args.post_h)
        out["mu_reactive"].append(rec)
        q = {a: (None if r is None else 1 - int(r["collided"])) for a, r in rec["outcomes"].items()}
        print(f"  mu=reactive state {si}: Q={''.join(str(q[a]) if q[a] is not None else '?' for a in PRIMS)}", flush=True)
        json.dump(out, open(args.out, "w"))
    print("EXP A PILOT DONE", flush=True)


if __name__ == "__main__":
    main()
