"""Experiment B — data-matched ensemble ablation (pre-registered 2026-10-21).

Three independent data histories H_A/H_B/H_C (base seeds 11/12/13), each:
base collection (800 eps, reactive + held-eps) -> train state member ->
DAgger round 1 (450 eps on-policy, eps 0.20) -> retrain -> DAgger round 2
-> retrain (20 epochs each, like the deployed members). Then single-union
models on the union of final aggregates (base counted once) at equal
epochs (20) and at data-ratio-scaled epochs (equal gradient steps).
Evaluation on L3, seeds 1e6+ep, n=300: K=1 members at 10/5 Hz, K=2 pairs
at 5 Hz, K=3 at 3.3 Hz, unions at 10/5 Hz. Everything paired by seed.
Usage: python scripts/exp_b_ensemble.py --stage all --device cuda
"""
import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from drwm.controller import ControllerConfig, WMController
from drwm.data import collect, load, merge, save
from drwm.envs.env import make_level_cfg
from drwm.eval import run_episodes
from drwm.train import load_checkpoint, save_checkpoint, train_wm

ap = argparse.ArgumentParser()
ap.add_argument("--stage", type=str, default="all", choices=["collect", "train", "eval", "all"])
ap.add_argument("--device", type=str, default="cuda")
ap.add_argument("--episodes", type=int, default=300)
ap.add_argument("--out", type=str, default="results/exp_b_ensemble.json")
ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--dagger-eps", type=int, default=450)
ap.add_argument("--base-eps", type=int, default=800); ap.add_argument("--workdir", type=str, default="")
args = ap.parse_args()
HIST = {"A": 11, "B": 12, "C": 13}
DATA, CK = os.path.join(args.workdir, "data/expb"), os.path.join(args.workdir, "ckpt/expb")
os.makedirs(DATA, exist_ok=True); os.makedirs(CK, exist_ok=True)
cfg_env = make_level_cfg("L3")
EPOCHS, DAGGER_EPS, BASE_EPS = args.epochs, args.dagger_eps, args.base_eps


def member_path(h): return f"{CK}/member_{h}.pt"
def data_path(h, stage): return f"{DATA}/H{h}_{stage}.npz"


def log(msg): print(msg, flush=True)


def build_history(h, seed):
    """base -> member -> dagger1 -> member -> dagger2 -> member (state variant)."""
    if os.path.exists(data_path(h, "d2")) and os.path.exists(member_path(h)):
        log(f"[{h}] exists, skip"); return
    base = collect(BASE_EPS, seed=seed, epsilon=0.05, random_ep_frac=0.10, env_cfg=cfg_env, verbose=False)
    save(base, data_path(h, "base")); log(f"[{h}] base {len(base['vec']):,} steps")
    m, _ = train_wm("state", base, horizon=15, epochs=EPOCHS, seed=seed, device=args.device, verbose=False)
    agg = base
    for rnd in (1, 2):
        d = collect(DAGGER_EPS, seed=seed + 7000 * rnd, epsilon=0.20, random_ep_frac=0.0,
                    env_cfg=cfg_env, policy=WMController(m.cpu(), ControllerConfig(horizon=15, device="cpu")), verbose=False)
        agg = merge([agg, d]); save(agg, data_path(h, f"d{rnd}"))
        m, hist = train_wm("state", agg, horizon=15, epochs=EPOCHS, seed=seed, device=args.device, verbose=False)
        log(f"[{h}] dagger{rnd}: {len(agg['vec']):,} steps, risk {hist[-1]['risk']:.3f}")
    save_checkpoint(m, member_path(h), extra={"history": hist, "stage": "dagger2", "hist": h})


def train_unions():
    sizes = {h: len(load(data_path(h, "d2"))["vec"]) for h in HIST}
    n_member = int(np.mean(list(sizes.values())))
    for combo in (("A", "B"), ("A", "C"), ("B", "C"), ("A", "B", "C")):
        parts = [load(data_path(combo[0], "d2"))]                       # includes its base
        for h in combo[1:]:                                             # others: DAgger part only (drop base rows)
            d = load(data_path(h, "d2")); nb = len(load(data_path(h, "base"))["vec"])
            parts.append({k: v[nb:] for k, v in d.items()})
        u = merge(parts); n_u = len(u["vec"])
        for mode in ("eqepoch", "eqsteps"):
            path = f"{CK}/union_{''.join(combo)}_{mode}.pt"
            if os.path.exists(path):
                continue
            ep = EPOCHS if mode == "eqepoch" else max(1, int(round(EPOCHS * n_member / n_u)))
            m, hist = train_wm("state", u, horizon=15, epochs=ep, seed=11, device=args.device, verbose=False)
            save_checkpoint(m, path, extra={"history": hist, "union": combo, "mode": mode, "n_steps_data": n_u, "epochs": ep})
            log(f"union {''.join(combo)} {mode}: {n_u:,} steps, {ep} epochs, risk {hist[-1]['risk']:.3f}")


def evaluate():
    out = json.load(open(args.out)) if os.path.exists(args.out) else {}
    ccfg = ControllerConfig(horizon=15)
    cells = []
    for h in HIST:
        for itv in (1, 2):
            cells.append((f"M{h}@{10/itv:.0f}Hz", [member_path(h)], itv))
    for a, b in itertools.combinations(HIST, 2):
        cells.append((f"K2_{a}{b}@5Hz", [member_path(a), member_path(b)], 2))
        cells.append((f"K2_{a}{b}@10Hz", [member_path(a), member_path(b)], 1))   # 2026-11-10: completes the K x f 2x2 (pre-registered)
    cells.append(("K3_ABC@3.3Hz", [member_path(h) for h in HIST], 3))
    for combo in ("AB", "AC", "BC", "ABC"):
        for mode in ("eqepoch", "eqsteps"):
            for itv in (1, 2):
                cells.append((f"U{combo}_{mode}@{10/itv:.0f}Hz", [f"{CK}/union_{combo}_{mode}.pt"], itv))
    for name, paths, itv in cells:
        if name in out:
            continue
        ctrl = WMController([load_checkpoint(p) for p in paths], ccfg)
        s = run_episodes(ctrl, n_episodes=args.episodes, replan_interval=itv, env_cfg=cfg_env)
        out[name] = {"success": s["success"]["mean"], "ci": s["success"]["ci95"], "collision": s["collision"]["mean"],
                     "timeout": s["timeout"]["mean"], "decide_ms": s["decide_ms_per_step"]["mean"],
                     "episodes": [e["success"] for e in s["episodes"]]}
        log(f"{name:22s} succ {out[name]['success']:.3f} {out[name]['ci']} coll {out[name]['collision']:.2f} decide {out[name]['decide_ms']:.2f} ms")
        json.dump(out, open(args.out, "w"), indent=1)
    log("EXP B DONE")


if args.stage in ("collect", "all"):
    for h, seed in HIST.items():
        build_history(h, seed)
if args.stage in ("train", "all"):
    train_unions()
if args.stage in ("eval", "all"):
    evaluate()
