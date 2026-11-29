"""Experiment C1 — score the R0 mechanism audit against the stored Experiment A true branches (PAPER_EVIDENCE 2026-11-19).
Common state distribution = the 200 pre-specified Exp A decision states (stratified from fresh behaviour episodes).
Reports: replay regression (rd_now == rd_recorded), flip rate rd vs r0, and for each continuation (mu1 MPC, mu2 reactive)
on the collision outcome Q = 1 - collided: beneficial flips (Q[rd] > Q[r0]), harmful (Q[rd] < Q[r0]), neutral; mean regret of
rd and r0 (max_a Q - Q[a]) with episode-cluster bootstrap CI on the paired difference.
Usage: python scripts/c1_audit_score.py isaac/results/c1_audit_r0_op3b.json isaac/results/exp_a_op3b.json"""
import json, sys
import numpy as np
from itertools import combinations
R = json.load(open(sys.argv[1])); A = json.load(open(sys.argv[2])); PR = [0, 1, 2, 3, 4, 5, 6]
base = {b["state_idx"]: b for b in A["base"] if not b.get("skipped")}
rows = [r for r in R["rows"] if not r.get("skipped") and r["state_idx"] in base]
print(f"states {len(rows)}; replay regression rd_now==rd_recorded: {sum(r['rd_now']==r['rd_recorded'] for r in rows)}/{len(rows)}; max |vec diff| {max(r['vec_match'] for r in rows):.2e}")
flips = [r for r in rows if r["r0"] != r["rd_recorded"]]; print(f"flip rate rd vs r0: {len(flips)}/{len(rows)} = {len(flips)/len(rows):.3f}")
for mu in ("mpc", "reactive"):
    ben = harm = neu = 0; d = []; E = []; nspread = 0
    for r in rows:
        o = base[r["state_idx"]]["outcomes"][mu]; q = {a: (None if o[str(a)] is None else 1 - int(o[str(a)]["collided"])) for a in PR}
        v = [x for x in q.values() if x is not None]
        if not v or q[r["rd_recorded"]] is None or q[r["r0"]] is None: continue
        if max(v) > min(v): nspread += 1
        best = max(v); d.append((best - q[r["rd_recorded"]]) - (best - q[r["r0"]])); E.append(r["ep"])
        if r["r0"] != r["rd_recorded"]:
            ben += q[r["rd_recorded"]] > q[r["r0"]]; harm += q[r["rd_recorded"]] < q[r["r0"]]; neu += q[r["rd_recorded"]] == q[r["r0"]]
    d = np.asarray(d, float); E = np.asarray(E); ue = np.unique(E); idx = [np.flatnonzero(E == e) for e in ue]; rng = np.random.default_rng(0)
    bs = np.array([d[np.concatenate([idx[p] for p in rng.integers(0, len(ue), len(ue))])].mean() for _ in range(20000)])
    print(f"[mu={mu}] n={len(d)} (spread states {nspread}); flips: beneficial {ben} harmful {harm} neutral {neu}; regret(rd) - regret(r0) = {d.mean():+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]")
