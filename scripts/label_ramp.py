"""Week-3 Step 2b — per-step ramp risk labels for ALL 48 two-phase candidates
at every collected state (the gate's own semantics: hard 0.38 m, soft 0.70 m,
running-min clearance). No Isaac needed; runs on any machine with torch.
Usage: python scripts/label_ramp.py results/w3_states.npz results/w3_labels.npz [--op 3]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "isaac"))
import numpy as np

from ops import OPS
from drwm.controller import GeometricScorer, candidate_sequences, REOBSERVE

HARD, SOFT, H = 0.38, 0.70, 25

ap = argparse.ArgumentParser()
ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("--op", type=int, default=3)
args = ap.parse_args()
op = OPS[args.op]
scorer = GeometricScorer(robot_radius=0.30, accel=1.0, brake=float(op.brake_limit), speed_scale=op.speed_cap)
seqs, _ = candidate_sequences(H)
seqs = seqs[seqs[:, 0] != REOBSERVE]
d = np.load(args.inp)
n = len(d["vec"])
labels = np.zeros((n, len(seqs), H), dtype=np.float16)
t0 = time.time()
traj_cache = {}
for i in range(n):
    st = {"vec": d["vec"][i], "grid": d["grid"][i]}
    v0 = round(float(st["vec"][3]), 3)
    for c, s in enumerate(seqs):
        key = (int(s[0]), int(s[-1]), v0)
        traj = traj_cache.get(key)
        if traj is None:
            traj = scorer.rollout_pose(s, v0=v0); traj_cache[key] = traj
        clear = scorer.clearance_profile(traj, st)
        labels[i, c] = np.clip((SOFT - clear) / (SOFT - HARD), 0.0, 1.0)
    if (i + 1) % 2000 == 0:
        print(f"  {i+1}/{n} ({time.time()-t0:.0f}s)  frac infeasible so far {(labels[:i+1].max(-1) >= 1).mean():.3f}", flush=True)
np.savez_compressed(args.out, seqs=seqs, ramp=labels)
print(f"saved {args.out}: {labels.shape}, frac candidates infeasible {(labels.max(-1) >= 1).mean():.3f}")
print("LABEL DONE", flush=True)
