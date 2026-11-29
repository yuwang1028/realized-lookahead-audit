"""Phase A — last-recoverable-state counterfactual test with TRUE branch
rollouts by deterministic replay (pre-registered in PAPER_EVIDENCE).

Closes the gap left by the seven learned-WM rounds: their recoverability
label was ANALYTIC (commitment envelope, collect_boundary.recoverable)
because Isaac envs cannot be snapshotted. Here we reconstruct any state by
replaying the executed action prefix from the episode seed, then branch
every primitive in the real physics.

Phases:
  --determinism  replay 10 recorded prefixes open-loop; final pose must be
                 within 2 cm of the record (abort + report otherwise)
  --collect      frozen learned WM drives (intervene-only config), MPC
                 shadowed every step; record divergence states, analytic
                 recoverability per primitive, intervene-head output;
                 select states per the pre-registration
  --branch       for each selected state x primitive: replay prefix, hold
                 the primitive REC_H steps, continue with nominal MPC;
                 true_recoverable = no collision within POST_H steps
  --analyze      A1 / A2 / A3 against the pre-registered thresholds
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
from collect_boundary import recoverable, REC_H, PRIMS

POST_H = 100          # steps after the branch in which a collision = unrecoverable
SEED0 = 1_000_000     # frozen test seeds, as in every closed-loop number
HARD = 0.30 + 0.08


DEV = "cuda" if torch.cuda.is_available() else "cpu"
LABEL_EVERY = 8       # analytic recoverability at every k-th divergence (cost control)


def build(op, ckpt_dir, interv_gain):
    from drwm.controller import (WMController, MPCController, ControllerConfig,
                                 GeometricScorer)
    from drwm.train import load_checkpoint
    members = [load_checkpoint(p, device=DEV) for p in
               sorted(glob.glob(os.path.join(ckpt_dir, "iwm_state_s*.pt")))]
    wm = WMController(members, ControllerConfig(
        horizon=25, lambda_risk=4.0, lambda_unc=0.5, incumbency=0.08,
        intervene_gain=interv_gain, device=DEV))
    mpc = MPCController(horizon=25, brake=float(op.brake_limit), accel=1.0,
                        robot_radius=0.30, speed_scale=op.speed_cap)
    scorer = GeometricScorer(robot_radius=0.30, accel=1.0,
                             brake=float(op.brake_limit), speed_scale=op.speed_cap)
    return wm, mpc, scorer, members


def p_intervene(members, state) -> float:
    vec = torch.as_tensor(state["vec"], device=DEV).unsqueeze(0)
    grid = torch.as_tensor(state["grid"], device=DEV).unsqueeze(0)
    with torch.no_grad():
        ps = [torch.sigmoid(m.intervene(m.encode(vec, grid))).item() for m in members]
    return float(np.mean(ps))


def run_prefix(env, seed, actions):
    """Reset to seed and replay `actions` open-loop; returns (obs, tracker,
    done, info). The tracker is rebuilt from the replayed observations so a
    continuation policy sees exactly what it would have seen."""
    from drwm.state import ObstacleTracker
    obs = env.reset(seed=seed)
    tracker = ObstacleTracker(dt=0.1)
    tracker.update(obs["detections"])
    done, info = False, {}
    for a in actions:
        obs, _r, done, info = env.step(int(a))
        tracker.update(obs["detections"])
        if done:
            break
    return obs, tracker, done, info


# ----------------------------------------------------------------- collect
def collect(env, op, wm, mpc, scorer, members, episodes, out):
    from drwm.state import ObstacleTracker, build_state
    episodes_rec = []
    for ep in range(episodes):
        seed = SEED0 + ep
        obs = env.reset(seed=seed)
        tracker = ObstacleTracker(dt=0.1); tracker.update(obs["detections"])
        mpc._last_action = None
        actions, divs = [], []
        done, step = False, 0
        while not done and step < 1200:
            state = build_state(obs, tracker)
            a_wm = wm.act(state)
            a_mpc = mpc.act(state)
            if a_wm != a_mpc:
                d = {"step": step, "a_wm": int(a_wm), "a_mpc": int(a_mpc),
                     "p_int": p_intervene(members, state), "analytic": None,
                     "intervene_label": None}
                if len(divs) % LABEL_EVERY == 0:   # analytic label on a subsample
                    v0 = float(state["vec"][3])
                    rec = {int(a): bool(recoverable(scorer, state, a, v0, HARD)) for a in PRIMS}
                    d["analytic"] = rec
                    d["intervene_label"] = int((not rec[int(a_wm)]) and any(rec.values()))
                divs.append(d)
            obs, _r, done, info = env.step(a_wm)
            tracker.update(obs["detections"])
            actions.append(int(a_wm)); step += 1
        pose = env._pose2d()
        episodes_rec.append({"ep": ep, "seed": seed, "actions": actions,
                             "outcome": "success" if info["success"] else
                                        "collision" if info["collision"] else "timeout",
                             "final_pose": [float(x) for x in pose], "divergences": divs})
        print(f"  ep {ep+1}/{episodes}: {episodes_rec[-1]['outcome']} steps={step} "
              f"divergences={len(divs)}", flush=True)
        json.dump(episodes_rec, open(out, "w"))
    return episodes_rec


def select_states(episodes_rec, max_states):
    """Pre-registered: per failed episode, the FIRST divergence plus up to
    two later ones with intervene_label=1; failed (collision) episodes first."""
    sel = []
    order = sorted(episodes_rec, key=lambda e: {"collision": 0, "timeout": 1, "success": 2}[e["outcome"]])
    for e in order:
        if e["outcome"] == "success" or not e["divergences"]:
            continue
        picks = [e["divergences"][0]]
        later = [d for d in e["divergences"][1:] if d.get("intervene_label") == 1]
        # spread the later picks over the episode
        if later:
            idx = np.linspace(0, len(later) - 1, min(2, len(later))).astype(int)
            picks += [later[i] for i in sorted(set(idx))]
        for d in picks:
            sel.append({"ep": e["ep"], "seed": e["seed"], "step": d["step"],
                        "a_wm": d["a_wm"], "a_mpc": d["a_mpc"], "p_int": d["p_int"],
                        "analytic": d["analytic"], "intervene_label": d["intervene_label"],
                        "outcome": e["outcome"]})
    return sel[:max_states]


# ----------------------------------------------------------------- determinism
def determinism(env, episodes_rec, n=10):
    worst = 0.0
    for e in episodes_rec[:n]:
        obs, tracker, done, info = run_prefix(env, e["seed"], e["actions"])
        pose = env._pose2d()
        err = float(np.linalg.norm(np.asarray(pose[:2]) - np.asarray(e["final_pose"][:2])))
        worst = max(worst, err)
        print(f"  ep {e['ep']}: replay pose err {err*100:.1f} cm  "
              f"({len(e['actions'])} steps, recorded {e['outcome']})", flush=True)
    print(f"DETERMINISM worst error {worst*100:.1f} cm -> {'OK' if worst < 0.02 else 'FAIL'}", flush=True)
    return worst < 0.02


# ----------------------------------------------------------------- branch
def branch(env, op, mpc, episodes_rec, selected, out):
    from drwm.state import build_state
    by_ep = {e["ep"]: e for e in episodes_rec}
    results = []
    from drwm.controller import GeometricScorer
    scorer = GeometricScorer(robot_radius=0.30, accel=1.0,
                             brake=float(op.brake_limit), speed_scale=op.speed_cap)
    for i, s in enumerate(selected):
        prefix = by_ep[s["ep"]]["actions"][:s["step"]]
        true_rec = {}
        for a in PRIMS:
            obs, tracker, done, info = run_prefix(env, s["seed"], prefix)
            if done:                      # prefix itself ended (shouldn't)
                true_rec[int(a)] = None; continue
            if s.get("analytic") is None:   # label deferred to here (cost control)
                st = build_state(obs, tracker); v0 = float(st["vec"][3])
                s["analytic"] = {int(b): bool(recoverable(scorer, st, b, v0, HARD)) for b in PRIMS}
                s["intervene_label"] = int((not s["analytic"][s["a_wm"]]) and any(s["analytic"].values()))
            collided = False
            for _ in range(REC_H):        # hold the primitive
                obs, _r, done, info = env.step(int(a)); tracker.update(obs["detections"])
                if done:
                    collided = bool(info["collision"]); break
            if not done:                  # nominal-MPC continuation
                mpc._last_action = None
                for _ in range(POST_H):
                    state = build_state(obs, tracker)
                    obs, _r, done, info = env.step(mpc.act(state)); tracker.update(obs["detections"])
                    if done:
                        collided = bool(info["collision"]); break
            true_rec[int(a)] = not collided
        r = dict(s); r["true"] = true_rec
        results.append(r)
        agree = np.mean([true_rec[a] == s["analytic"][str(a) if str(a) in s["analytic"] else a]
                         for a in PRIMS if true_rec[a] is not None])
        print(f"  state {i+1}/{len(selected)} ep{s['ep']} t{s['step']}: true_rec="
              f"{''.join('1' if true_rec[a] else '0' for a in PRIMS)} "
              f"a_wm={s['a_wm']} a_mpc={s['a_mpc']} analytic-agree {agree:.2f}", flush=True)
        json.dump(results, open(out, "w"))
    return results


# ----------------------------------------------------------------- analyze
def analyze(results):
    def an(s, a):
        return s["analytic"][str(a)] if str(a) in s["analytic"] else s["analytic"][a]
    pairs = [(an(s, a), s["true"][str(a)] if str(a) in s["true"] else s["true"][a])
             for s in results for a in PRIMS]
    pairs = [(x, y) for x, y in pairs if y is not None]
    a1 = np.mean([x == y for x, y in pairs])
    print(f"A1 analytic-vs-true agreement: {a1:.3f} over {len(pairs)} (s,a) pairs -> "
          f"{'VALID (>=0.90)' if a1 >= 0.90 else 'INVALID (<0.70)' if a1 < 0.70 else 'intermediate'}")
    def tr(s, a):
        return s["true"][str(a)] if str(a) in s["true"] else s["true"][a]
    with_rec = [s for s in results if any(tr(s, a) for a in PRIMS)]
    wm_bad = np.mean([not tr(s, s["a_wm"]) for s in with_rec]) if with_rec else float("nan")
    mpc_ok = np.mean([tr(s, s["a_mpc"]) for s in with_rec]) if with_rec else float("nan")
    print(f"A2 at {len(with_rec)} states with a truly recoverable action: WM's action "
          f"unrecoverable {wm_bad:.2f} (pred >=0.50) | MPC's recoverable {mpc_ok:.2f} (pred >=0.80) -> "
          f"{'PASS' if wm_bad >= 0.5 and mpc_ok >= 0.8 else 'FAIL'}")
    crit = [s for s in with_rec if not tr(s, s["a_wm"])]
    a3 = np.mean([s["p_int"] > 0.5 for s in crit]) if crit else float("nan")
    print(f"A3 intervene head fires at {len(crit)} truly-critical states: {a3:.2f} (pred >=0.70) -> "
          f"{'PASS' if a3 >= 0.7 else 'FAIL'}")
    print("per-primitive true recoverability rate:",
          {a: round(float(np.mean([tr(s, a) for s in results if tr(s, a) is not None])), 2) for a in PRIMS})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", type=int, default=3)
    ap.add_argument("--ckpt-dir", type=str, default="../ckpt/iwm_op3b_bc")
    ap.add_argument("--interv-gain", type=float, default=1.0)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--max-states", type=int, default=120)
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--determinism", action="store_true")
    ap.add_argument("--branch", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--out-dir", type=str, default="results/phaseA")
    args = ap.parse_args()
    op = OPS[args.op]
    os.makedirs(args.out_dir, exist_ok=True)
    f_ep = os.path.join(args.out_dir, "episodes.json")
    f_br = os.path.join(args.out_dir, "branches.json")

    if args.analyze and not (args.collect or args.determinism or args.branch):
        analyze(json.load(open(f_br))); return

    from bridge import IsaacNavEnv
    env = IsaacNavEnv(op, seed=0)
    wm, mpc, scorer, members = build(op, args.ckpt_dir, args.interv_gain)

    if args.collect:
        episodes_rec = collect(env, op, wm, mpc, scorer, members, args.episodes, f_ep)
    else:
        episodes_rec = json.load(open(f_ep))
    if args.determinism:
        if not determinism(env, episodes_rec):
            print("ABORT: replay is not deterministic; Phase A infeasible as designed", flush=True)
            return
    if args.branch:
        selected = select_states(episodes_rec, args.max_states)
        print(f"selected {len(selected)} states from {len(episodes_rec)} episodes "
              f"({sum(e['outcome']=='collision' for e in episodes_rec)} collisions, "
              f"{sum(e['outcome']=='timeout' for e in episodes_rec)} timeouts)", flush=True)
        results = branch(env, op, mpc, episodes_rec, selected, f_br)
        analyze(results)


if __name__ == "__main__":
    main()
