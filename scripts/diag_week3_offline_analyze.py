"""Week-3 Step 1 statistics: learned vs analytic candidate risk against the
TRUE Phase A branch labels, with episode-clustered bootstrap CIs (states
of one episode are not independent; 48 candidates of one state even less).
Usage: python scripts/diag_week3_offline_analyze.py [isaac/results/diag_week3_offline.json]"""
import json
import sys

import numpy as np

P = sys.argv[1] if len(sys.argv) > 1 else "isaac/results/diag_week3_offline.json"
D = json.load(open(P))
seqs = np.array(D["seqs"]); first = seqs[:, 0]
S = D["states"]
PRIMS = [0, 1, 2, 3, 4, 5, 6]
GATE = 0.9
rng = np.random.default_rng(0)


def auc(score, label):
    """P(score_pos > score_neg) with ties 0.5; label 1 = unrecoverable."""
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    gt = (pos[:, None] > neg[None, :]).mean(); eq = (pos[:, None] == neg[None, :]).mean()
    return gt + 0.5 * eq


def clustered(fn, B=5000):
    eps = sorted(set(s["ep"] for s in S)); by = {e: [s for s in S if s["ep"] == e] for e in eps}
    point = fn(S)
    vals = []
    for _ in range(B):
        pick = rng.choice(eps, len(eps), replace=True)
        vals.append(fn([s for e in pick for s in by[e]]))
    vals = np.array(vals); vals = vals[~np.isnan(vals)]
    return point, np.percentile(vals, 2.5), np.percentile(vals, 97.5)


# ---- primitive level: score of primitive a = min over candidates with first==a (best continuation)
def prim_table(states):
    rows = []
    for s in states:
        L = np.array(s["learned"]); A = np.array(s["analytic"]); C = np.array(s["clear"])
        for a in PRIMS:
            m = first == a
            rows.append((float(L[m].min()), float(A[m].min()), float(C[m].max()), 0 if s["true"][str(a)] else 1,
                         int(a == s["a_wm"]), float(s["p_int"])))
    return np.array(rows)


def auc_learned(states): t = prim_table(states); return auc(t[:, 0], t[:, 3])
def auc_analytic(states): t = prim_table(states); return auc(t[:, 1], t[:, 3])
def auc_clear(states): t = prim_table(states); return auc(-t[:, 2], t[:, 3])
def gate_recall_learned(states): t = prim_table(states); u = t[t[:, 3] == 1]; return (u[:, 0] >= GATE).mean()
def gate_recall_analytic(states): t = prim_table(states); u = t[t[:, 3] == 1]; return (u[:, 1] >= GATE).mean()
def gate_fr_learned(states): t = prim_table(states); r = t[t[:, 3] == 0]; return (r[:, 0] >= GATE).mean()
def gate_fr_analytic(states): t = prim_table(states); r = t[t[:, 3] == 0]; return (r[:, 1] >= GATE).mean()
def mean_risk_unrec(states): t = prim_table(states); return t[t[:, 3] == 1, 0].mean()
def mean_risk_rec(states): t = prim_table(states); return t[t[:, 3] == 0, 0].mean()


T = prim_table(S)
print(f"{len(S)} states, {len(T)} (state, primitive) pairs, {int(T[:,3].sum())} truly unrecoverable, "
      f"{len(set(s['ep'] for s in S))} episodes (clusters)\n")
print("primitive-level ranking of UNRECOVERABLE branches (score = best-continuation risk), episode-clustered 95%:")
for name, fn in [("AUC learned ensemble risk", auc_learned), ("AUC analytic ramp risk", auc_analytic),
                 ("AUC analytic clearance (neg)", auc_clear)]:
    p, lo, hi = clustered(fn); print(f"  {name:32s} {p:.3f} [{lo:.3f}, {hi:.3f}]")
print(f"\ngate at {GATE} (what the S1-analog selector would reject):")
for name, fn in [("recall on unrecoverable, learned", gate_recall_learned), ("recall on unrecoverable, analytic", gate_recall_analytic),
                 ("false-reject on recoverable, learned", gate_fr_learned), ("false-reject on recoverable, analytic", gate_fr_analytic)]:
    p, lo, hi = clustered(fn); print(f"  {name:38s} {p:.3f} [{lo:.3f}, {hi:.3f}]")
for name, fn in [("mean learned risk | unrecoverable", mean_risk_unrec), ("mean learned risk | recoverable", mean_risk_rec)]:
    p, lo, hi = clustered(fn); print(f"  {name:38s} {p:.3f} [{lo:.3f}, {hi:.3f}]")

print("\ncalibration of learned best-continuation risk (bin -> empirical unrecoverable rate, n):")
bins = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.01]
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (T[:, 0] >= lo) & (T[:, 0] < hi)
    if m.sum():
        print(f"  [{lo:.1f},{hi:.1f}) -> {T[m,3].mean():.2f}  n={int(m.sum())}")

# ---- the WM's own chosen action at truly critical states
crit = T[(T[:, 4] == 1) & (T[:, 3] == 1)]
print(f"\nWM's chosen action at states where it is truly unrecoverable: n={len(crit)}, "
      f"learned risk mean {crit[:,0].mean():.2f}, >= gate {int((crit[:,0]>=GATE).sum())}/{len(crit)}, "
      f"analytic ramp mean {crit[:,1].mean():.2f}")

# ---- candidate level (48 per state): learned vs analytic ramp, per-state correlation, clustered by episode
def cand_corr(states):
    cs = []
    for s in states:
        L = np.array(s["learned"]); A = np.array(s["analytic"])
        if A.std() > 0 and L.std() > 0:
            cs.append(np.corrcoef(L, A)[0, 1])
    return np.mean(cs) if cs else np.nan


def cand_gate_agree(states):
    """among analytically infeasible candidates (ramp==1), fraction with learned >= GATE"""
    L = np.concatenate([np.array(s["learned"]) for s in states]); A = np.concatenate([np.array(s["analytic"]) for s in states])
    return (L[A >= 1.0] >= GATE).mean() if (A >= 1.0).any() else np.nan


def cand_feasible_frac_analytic(states):
    A = np.concatenate([np.array(s["analytic"]) for s in states]); return (A >= 1.0).mean()


def cand_feasible_frac_learned(states):
    L = np.concatenate([np.array(s["learned"]) for s in states]); return (L >= GATE).mean()


def member_disagreement(states):
    return np.mean([np.array(s["learned_members"]).std(0).mean() for s in states])


print("\ncandidate level (48 candidates x state), episode-clustered 95%:")
for name, fn in [("mean per-state corr(learned, analytic ramp)", cand_corr),
                 ("P(learned >= gate | analytic infeasible)", cand_gate_agree),
                 ("frac candidates analytic-infeasible", cand_feasible_frac_analytic),
                 ("frac candidates learned >= gate", cand_feasible_frac_learned),
                 ("mean member std of risk", member_disagreement)]:
    p, lo, hi = clustered(fn, B=2000); print(f"  {name:44s} {p:.3f} [{lo:.3f}, {hi:.3f}]")
