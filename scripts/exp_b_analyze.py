"""Experiment B — pre-registered analysis (PAPER_EVIDENCE 2026-11-13).
For one OP: the 2-s arm (Experiment A file) and the native-hold arm (exp_b file) share
states and planner choices. Per protocol arm (hold x continuation x outcome), on ALL
states (primary) and spread states (secondary): per-planner mean regret with
episode-cluster CIs; pairwise paired differences; Kendall tau vs the closed-loop
success order over planners with closed-loop cells; safety->progress rank shifts;
fraction of states with any candidate spread.
Usage: python scripts/exp_b_analyze.py isaac/results/exp_a_op4.json isaac/results/exp_b_op4_native.json OP4"""
import json, sys
import numpy as np
from itertools import combinations
A = json.load(open(sys.argv[1])); B = json.load(open(sys.argv[2])); OP = sys.argv[3]
import fresh_choices; print("fresh reactive choices applied:", fresh_choices.apply(A))
PR = [0, 1, 2, 3, 4, 5, 6]; NAMES = ["mpc", "vo", "dwa", "reactive", "rd", "riskhead"]
CL = {"OP4": {"mpc": 0.85, "vo": 0.41, "dwa": 0.47, "reactive": 0.08}, "OP3b": {"mpc": 0.47, "reactive": 0.27, "rd": 0.47, "riskhead": 0.0}}[OP]
choices = {b["state_idx"]: b["choices"] for b in A["base"] if not b.get("skipped")}
eps = {b["state_idx"]: b["ep"] for b in A["base"] if not b.get("skipped")}
arms = {"2s": {b["state_idx"]: b["outcomes"] for b in A["base"] if not b.get("skipped")},
        "native": {b["state_idx"]: b["outcomes"] for b in B["base"]}}

def qvals(outc, mu, metric):
    o = outc[mu]
    if metric == "collision":
        return {a: (None if o[str(a)] is None else 1 - int(o[str(a)]["collided"])) for a in PR}
    return {a: (None if o[str(a)] is None else (-1.0 if o[str(a)]["collided"] else o[str(a)]["progress"])) for a in PR}

def cci(vals, ep, B=20000, seed=0):
    vals = np.asarray(vals, float); ep = np.asarray(ep); ue = np.unique(ep); idx = [np.flatnonzero(ep == e) for e in ue]
    rng = np.random.default_rng(seed); ms = [vals[np.concatenate([idx[p] for p in rng.integers(0, len(ue), len(ue))])].mean() for _ in range(B)]
    return vals.mean(), np.percentile(ms, 2.5), np.percentile(ms, 97.5)

def kendall(score, ref):
    keys = [k for k in score if k in ref]; c = d = 0
    for x, y in combinations(keys, 2):
        s = np.sign(score[x] - score[y]) * np.sign(ref[x] - ref[y]); c += s > 0; d += s < 0
    return (c - d) / max(c + d, 1), len(keys)

print(f"== {OP}: states 2s={len(arms['2s'])} native={len(arms['native'])}")
ranks = {}
for hold in ("2s", "native"):
    for mu in ("mpc", "reactive"):
        for metric in ("collision", "progress"):
            rows = []
            for i, outc in arms[hold].items():
                if i not in choices: continue
                q = qvals(outc, mu, metric); v = [x for x in q.values() if x is not None]
                if not v: continue
                best = max(v); rows.append({"ep": eps[i], "spread": best - min(v) > 1e-9, **{n: (None if q[choices[i][n]] is None else best - q[choices[i][n]]) for n in NAMES}})
            for subset, lab in ((rows, "ALL"), ([r for r in rows if r["spread"]], "spread")):
                if not subset: continue
                m = {}; line = []
                for n in NAMES:
                    v = [r[n] for r in subset if r[n] is not None]; e = [r["ep"] for r in subset if r[n] is not None]
                    mm, lo, hi = cci(v, e); m[n] = mm; line.append(f"{n} {mm:.2f}[{lo:.2f},{hi:.2f}]")
                tau, k = kendall({n: -m[n] for n in NAMES}, CL)
                order = sorted(NAMES, key=lambda n: m[n]); ranks[(hold, mu, metric, lab)] = order
                print(f"[{hold:6s} mu={mu:8s} {metric:9s} {lab:6s} n={len(subset):3d} spread-frac={np.mean([r['spread'] for r in rows]):.2f}] tau={tau:+.2f}(k={k}) order={order}")
                print("     " + "  ".join(line))
                if lab == "ALL":
                    for a, b in (("rd", "riskhead"), ("rd", "mpc"), ("reactive", "mpc"), ("vo", "mpc"), ("dwa", "mpc")):
                        v = [r[a] - r[b] for r in subset if r[a] is not None and r[b] is not None]; e = [r["ep"] for r in subset if r[a] is not None and r[b] is not None]
                        mm, lo, hi = cci(v, e); print(f"       {a}-{b} {mm:+.3f} [{lo:+.3f},{hi:+.3f}]")
print("\nsafety->progress rank shift (ALL states):")
for hold in ("2s", "native"):
    for mu in ("mpc", "reactive"):
        a = ranks.get((hold, mu, "collision", "ALL")); b = ranks.get((hold, mu, "progress", "ALL"))
        if a and b: print(f"  {hold:6s} mu={mu:8s}: " + ", ".join(f"{n} {a.index(n)+1}->{b.index(n)+1}" for n in NAMES if abs(a.index(n) - b.index(n)) >= 2) or "  none")
