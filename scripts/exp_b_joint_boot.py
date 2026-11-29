"""Experiment B — joint uncertainty of closed-loop order and regret order (PAPER_EVIDENCE 2026-11-16).
Closed-loop cells resampled by episode index (index-paired across cells); regret vectors by episode
cluster. Descriptive only. Usage: python scripts/exp_b_joint_boot.py [B]"""
import json, sys
import numpy as np
from itertools import combinations
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
A = json.load(open("isaac/results/exp_a_op4.json")); B = json.load(open("isaac/results/exp_b_op4_native.json"))
import fresh_choices; print("fresh reactive choices applied:", fresh_choices.apply(A))
PR = [0, 1, 2, 3, 4, 5, 6]
CLE = {"mpc": np.asarray(json.load(open("results/isaac_q1_op4_A_hold.json"))["mpc"]["episodes"], float),
       "reactive": np.asarray(json.load(open("results/isaac_q1_op4_A_hold.json"))["reactive"]["episodes"], float),
       "dwa": np.asarray(json.load(open("results/isaac_q1_op4_A_dwa.json"))["reactive"]["episodes"], float),
       "vo": np.asarray(json.load(open("results/isaac_q1_op4_A_vo.json"))["reactive"]["episodes"], float)}
NAMES = list(CLE); NCL = len(CLE["mpc"]); assert all(len(v) == NCL for v in CLE.values())
print("closed-loop means:", {n: round(float(v.mean()), 2) for n, v in CLE.items()}, "n =", NCL)
choices = {b["state_idx"]: b["choices"] for b in A["base"] if not b.get("skipped")}
eps = {b["state_idx"]: b["ep"] for b in A["base"] if not b.get("skipped")}
arms = {"2s": {b["state_idx"]: b["outcomes"] for b in A["base"] if not b.get("skipped")},
        "native": {b["state_idx"]: b["outcomes"] for b in B["base"]}}

def qvals(outc, mu, metric):
    o = outc[mu]
    if metric == "collision":
        return {a: (None if o[str(a)] is None else 1 - int(o[str(a)]["collided"])) for a in PR}
    return {a: (None if o[str(a)] is None else (-1.0 if o[str(a)]["collided"] else o[str(a)]["progress"])) for a in PR}

def gamma(score, ref):
    c = d = 0
    for x, y in combinations(list(score), 2):
        s = np.sign(score[x] - score[y]) * np.sign(ref[x] - ref[y]); c += s > 0; d += s < 0
    return (c - d) / max(c + d, 1)

pairs = list(combinations(NAMES, 2))
rng = np.random.default_rng(0)
# closed-loop-only order probabilities (shared draws across arms for comparability)
cl_draw = rng.integers(0, NCL, (NB, NCL))
CLB = np.stack([CLE[n][cl_draw].mean(axis=1) for n in NAMES])  # k x NB
print("closed-loop-only pairwise P(x>y): " + "  ".join(f"{x}>{y} {np.mean(CLB[NAMES.index(x)] > CLB[NAMES.index(y)]):.2f}" for x, y in pairs))
print(f"closed-loop-only P(reactive last)={np.mean([all(CLB[NAMES.index('reactive'), b] < CLB[j, b] for j, n in enumerate(NAMES) if n != 'reactive') for b in range(NB)]):.2f}")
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
            E = np.asarray(E); M = np.asarray([R[n] for n in NAMES], float)
            ue = np.unique(E); idx = [np.flatnonzero(E == e) for e in ue]
            gam = np.empty(NB); conc = np.zeros(len(pairs)); r_reg = r_cl = r_both = 0
            for b in range(NB):
                sel = np.concatenate([idx[p] for p in rng.integers(0, len(ue), len(ue))])
                mb = M[:, sel].mean(axis=1); sc = {n: -mb[j] for j, n in enumerate(NAMES)}
                cl = {n: CLB[j, b] for j, n in enumerate(NAMES)}
                gam[b] = gamma(sc, cl)
                a = all(sc['reactive'] < sc[n] for n in NAMES if n != 'reactive'); c = all(cl['reactive'] < cl[n] for n in NAMES if n != 'reactive')
                r_reg += a; r_cl += c; r_both += a and c
                for pi, (x, y) in enumerate(pairs):
                    conc[pi] += (np.sign(sc[x] - sc[y]) * np.sign(cl[x] - cl[y])) > 0
            lo, hi = np.percentile(gam, [2.5, 97.5])
            print(f"[{hold:6s} mu={mu:8s} {metric:9s} n={len(E):3d} clusters={len(ue):3d}] joint gamma mean={gam.mean():+.2f} CI[{lo:+.2f},{hi:+.2f}] P(gamma>0)={np.mean(gam>0):.2f}")
            print(f"     P(reactive last): regret={r_reg/NB:.2f} closed-loop={r_cl/NB:.2f} both={r_both/NB:.2f}")
            print("     joint pair concordance: " + "  ".join(f"{x}~{y} {conc[pi]/NB:.2f}" for pi, (x, y) in enumerate(pairs)))
