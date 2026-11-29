"""Label horizon x rollout horizon 2x2 (follow-up, pre-registered
2026-10-21). Reuses the existing per-H checkpoints: each model trained
with label/rollout horizon L is deployed with rollout horizon R.
Usage: python scripts/horizon_2x2.py --episodes 200
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from drwm.controller import ControllerConfig, WMController
from drwm.envs.env import EnvConfig
from drwm.eval import run_episodes
from drwm.train import load_checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--out", type=str, default="results/horizon_2x2.json")
args = ap.parse_args()
CK = os.path.join(os.path.dirname(__file__), "..", "ckpt")
CONFIGS = [("b1.2", 1.2, ["", "_s1", "_s2"]), ("b0.6", 0.6, [""])]
out = json.load(open(args.out)) if os.path.exists(args.out) else {}
for tag, brake, seeds in CONFIGS:
    cfg = EnvConfig(accel=1.0, brake=brake)
    for sd in seeds:
        for L in (10, 15):
            m = load_checkpoint(os.path.join(CK, f"q2-{tag}{sd}_H{L}.pt"))
            for R in (10, 15):
                key = f"{tag}{sd or '_s0'}_L{L}_R{R}"
                if key in out:
                    print(f"skip {key}"); continue
                s = run_episodes(WMController(m, ControllerConfig(horizon=R)), n_episodes=args.episodes,
                                 replan_interval=1, env_cfg=cfg)
                out[key] = {"brake": brake, "seed": sd or "_s0", "L": L, "R": R,
                            "success": s["success"]["mean"], "collision": s["collision"]["mean"],
                            "timeout": s["timeout"]["mean"], "decide_ms": s["decide_ms_per_step"]["mean"],
                            "episodes": [e["success"] for e in s["episodes"]]}
                print(f"{key}: succ {out[key]['success']:.3f} coll {out[key]['collision']:.2f} decide {out[key]['decide_ms']:.2f} ms", flush=True)
                json.dump(out, open(args.out, "w"), indent=1)
print("2x2 DONE", flush=True)

# ---- analysis, exactly as pre-registered
rng = np.random.default_rng(0)
def paired(a, b):
    d = np.array(out[a]["episodes"]) - np.array(out[b]["episodes"]); bs = d[rng.integers(0, len(d), (20000, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
for tag, brake, seeds in CONFIGS:
    print(f"\n=== brake {brake} ===")
    print(f"{'seed':5s} {'L10R10':>7} {'L10R15':>7} {'L15R10':>7} {'L15R15':>7}   decide ms L10R10/L10R15/L15R10/L15R15")
    for sd in seeds:
        s = sd or "_s0"; c = {f"L{L}R{R}": out[f"{tag}{s}_L{L}_R{R}"] for L in (10, 15) for R in (10, 15)}
        print(f"{s:5s} " + " ".join(f"{c[k]['success']:7.3f}" for k in ("L10R10", "L10R15", "L15R10", "L15R15")) +
              "   " + "/".join(f"{c[k]['decide_ms']:.2f}" for k in ("L10R10", "L10R15", "L15R10", "L15R15")))
    # pooled over seeds: concatenate episodes across seeds (paired within seed)
    def pooled(cell):
        return np.concatenate([np.array(out[f"{tag}{sd or '_s0'}_{cell}"]["episodes"]) for sd in seeds])
    def ppaired(a, b):
        d = pooled(a) - pooled(b); bs = d[rng.integers(0, len(d), (20000, len(d)))].mean(1)
        return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    print(f"pooled means: " + " ".join(f"{k} {pooled(k).mean():.3f}" for k in ("L10_R10", "L10_R15", "L15_R10", "L15_R15")))
    for a, b, q in (("L10_R15", "L10_R10", "rollout effect at label 10"), ("L15_R15", "L15_R10", "rollout effect at label 15"),
                    ("L15_R10", "L10_R10", "label effect at rollout 10"), ("L15_R15", "L10_R15", "label effect at rollout 15"),
                    ("L15_R15", "L10_R15", "(L15,R15) vs (L10,R15): is label 10 recovered by rollout 15?")):
        m, lo, hi = ppaired(a, b); print(f"  {q:58s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}] {'excl 0' if lo > 0 or hi < 0 else 'incl 0'}")
