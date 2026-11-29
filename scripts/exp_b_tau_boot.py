"""Experiment B — post-hoc uncertainty on Kendall tau (PAPER_EVIDENCE 2026-11-14).
Episode-cluster bootstrap of the mean-regret vector over the analytic planners with
closed-loop cells; tau vs the fixed closed-loop order per resample; per-pair concordance
frequency. Descriptive only.
Usage: python scripts/exp_b_tau_boot.py isaac/results/exp_a_op4.json isaac/results/exp_b_op4_native.json OP4"""
import json, sys
import numpy as np
from itertools import combinations
A = json.load(open(sys.argv[1])); B = json.load(open(sys.argv[2])); OP = sys.argv[3]
import fresh_choices; print("fresh reactive choices applied:", fresh_choices.apply(A))
NB = int(sys.argv[4]) if len(sys.argv) > 4 else 20000
PR = [0, 1, 2, 3, 4, 5, 6]
CL = {"OP4": {"mpc": 0.85, "vo": 0.41, "dwa": 0.47, "reactive": 0.08}, "OP3b": {"mpc": 0.47, "reactive": 0.27, "rd": 0.47, "riskhead": 0.0}}[OP]
NAMES = list(CL)
choices = {b["state_idx"]: b["choices"] for b in A["base"] if not b.get("skipped")}
eps = {b["state_idx"]: b["ep"] for b in A["base"] if not b.get("skipped")}
arms = {"2s": {b["state_idx"]: b["outcomes"] for b in A["base"] if not b.get("skipped")},
        "native": {b["state_idx"]: b["outcomes"] for b in B["base"]}}

def qvals(outc, mu, metric):
    o = outc[mu]
    if metric == "collision":
        return {a: (None if o[str(a)] is None else 1 - int(o[str(a)]["collided"])) for a in PR}
    return {a: (None if o[str(a)] is None else (-1.0 if o[str(a)]["collided"] else o[str(a)]["progress"])) for a in PR}

def kendall(score, ref):
    c = d = 0
    for x, y in combinations(list(score), 2):
        s = np.sign(score[x] - score[y]) * np.sign(ref[x] - ref[y]); c += s > 0; d += s < 0
    return (c - d) / max(c + d, 1)

pairs = list(combinations(NAMES, 2))
print(f"== {OP}: tau bootstrap, B={NB}, planners={NAMES}, CL order={sorted(NAMES, key=lambda n: -CL[n])}")
for hold in ("2s", "native"):
    for mu in ("mpc", "reactive"):
        for metric in ("collision", "progress"):
            R = {n: [] for n in NAMES}; E = []
            for i, outc in arms[hold].items():
                if i not in choices: continue
                q = qvals(outc, mu, metric); v = [x for x in q.values() if x is not None]
                if not v: continue
                best = max(v)
                if any(q[choices[i][n]] is None for n in NAMES): continue
                E.append(eps[i])
                for n in NAMES: R[n].append(best - q[choices[i][n]])
            E = np.asarray(E); M = np.asarray([R[n] for n in NAMES], float)  # k x n
            ue = np.unique(E); idx = [np.flatnonzero(E == e) for e in ue]
            m0 = {n: M[j].mean() for j, n in enumerate(NAMES)}
            tau0 = kendall({n: -m0[n] for n in NAMES}, CL)
            rng = np.random.default_rng(0); taus = np.empty(NB); conc = np.zeros(len(pairs)); rlast = mfirst = 0
            for b in range(NB):
                sel = np.concatenate([idx[p] for p in rng.integers(0, len(ue), len(ue))])
                mb = M[:, sel].mean(axis=1); sc = {n: -mb[j] for j, n in enumerate(NAMES)}
                taus[b] = kendall(sc, CL)
                rlast += all(sc['reactive'] < sc[n] for n in NAMES if n != 'reactive'); mfirst += all(sc['mpc'] > sc[n] for n in NAMES if n != 'mpc')
                for pi, (x, y) in enumerate(pairs):
                    conc[pi] += (np.sign(sc[x] - sc[y]) * np.sign(CL[x] - CL[y])) > 0
            lo, hi = np.percentile(taus, [2.5, 97.5])
            print(f"[{hold:6s} mu={mu:8s} {metric:9s} n={len(E):3d} clusters={len(ue):3d}] tau={tau0:+.2f} CI[{lo:+.2f},{hi:+.2f}] P(tau>0)={np.mean(taus>0):.2f} P(tau>=0.67)={np.mean(taus>=0.665):.2f} mean={taus.mean():+.2f}")
            print(f"     P(reactive last)={rlast/NB:.2f}  P(mpc first)={mfirst/NB:.2f}")
            print("     pair concordance: " + "  ".join(f"{x}>{y} {conc[pi]/NB:.2f}" for pi, (x, y) in enumerate(pairs)))
