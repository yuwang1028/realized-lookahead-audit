"""Week-4 Step 2b statistics on the 98 Phase A states (pre-registered):
episode-clustered AUC and gate recall / false-reject on the TRUE per-primitive
recoverability labels, for the decoded-geometry clearance vs the analytic
clearance vs the learned risk head; all states, and the late (step > 32) /
early split used in Week-3 Step 1. Gate: clearance < 0.38 (geometry) or risk
>= 0.9 (learned). Per primitive we take the best continuation over the 7
second-phase candidates (max clearance / min risk), exactly as Week-3 did.
Usage: python scripts/week4_phaseA_analyze.py [isaac/results/diag_week4_offline.json]"""
import json, sys
import numpy as np

P = sys.argv[1] if len(sys.argv) > 1 else "isaac/results/diag_week4_offline.json"
D = json.load(open(P)); seqs = np.array(D["seqs"]); first = seqs[:, 0]
HARD, R_GATE, LATE = 0.38, 0.9, 32
PRIMS = sorted({int(a) for a in first})


def auc(score, y):
    """score: higher = more unrecoverable; y: 1 = truly unrecoverable."""
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def rows(states):
    out = []
    for s in states:
        ca, cd, lr = np.array(s["clear_analytic"]), np.array(s["clear_decoded"]), np.array(s["learned_risk"])
        for a in PRIMS:
            m = first == a
            out.append(dict(ep=s["ep"], late=s["step"] > LATE, unrec=0 if s["true"][str(a)] else 1,
                            an=-ca[m].max(), de=-cd[m].max(), lrn=lr[m].min(),
                            an_gate=ca[m].max() < HARD, de_gate=cd[m].max() < HARD, lrn_gate=lr[m].min() >= R_GATE))
    return out


def clustered(fn, R, B=4000, seed=0):
    rng = np.random.default_rng(seed); eps = sorted({r["ep"] for r in R}); by = {e: [r for r in R if r["ep"] == e] for e in eps}
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(eps), len(eps)); sample = [r for p in pick for r in by[eps[p]]]
        vals.append(fn(sample))
    vals = np.array(vals, dtype=float); vals = vals[~np.isnan(vals)]
    return (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if len(vals) else (np.nan, np.nan)


def report(name, R):
    y = np.array([r["unrec"] for r in R])
    print(f"\n[{name}] states={len({(r['ep'], r['late']) for r in R})} pairs={len(R)} unrecoverable={int(y.sum())}")
    for key, gk, label in (("an", "an_gate", "analytic clearance"), ("de", "de_gate", "DECODED geometry"), ("lrn", "lrn_gate", "learned risk head")):
        s = np.array([r[key] for r in R]); g = np.array([r[gk] for r in R])
        a = auc(s, y); lo, hi = clustered(lambda S: auc(np.array([r[key] for r in S]), np.array([r["unrec"] for r in S])), R)
        rec = g[y == 1].mean() if (y == 1).any() else np.nan; fr = g[y == 0].mean() if (y == 0).any() else np.nan
        rlo, rhi = clustered(lambda S: np.mean([r[gk] for r in S if r["unrec"] == 1]) if any(r["unrec"] == 1 for r in S) else np.nan, R)
        print(f"  {label:20s} AUC {a:.3f} [{lo:.2f},{hi:.2f}]  gate recall {rec:.3f} [{rlo:.2f},{rhi:.2f}]  false-reject {fr:.3f}")


R = rows(D["states"])
report("all", R); report("late (step>32)", [r for r in R if r["late"]]); report("early (step<=32)", [r for r in R if not r["late"]])
# agreement of the decoded gate with the analytic gate on all 48 candidates
agree = []; disagree_states = 0
for s in D["states"]:
    ca, cd = np.array(s["clear_analytic"]) < HARD, np.array(s["clear_decoded"]) < HARD
    agree.append((ca == cd).mean()); disagree_states += int((ca != cd).any())
print(f"\ncandidate-level gate agreement decoded vs analytic: {np.mean(agree):.3f}; states with any disagreement: {disagree_states}/{len(agree)}")
n_tr = [s["n_tracks"] for s in D["states"]]; print(f"tracks present per state: mean {np.mean(n_tr):.2f}, zero-track states {sum(1 for n in n_tr if n == 0)}")
