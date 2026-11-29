"""ICAPS Fig.: decision-level counterfactual action regret per planner at the two
Isaac operating points (Experiment A, pre-registered). Bars: safety regret under
the MPC continuation (mu1) with episode-cluster 95% CIs; hollow markers: the same
under the reactive continuation (mu2). Spread states only."""
import json, os
import numpy as np
import matplotlib.pyplot as plt
import figstyle as S
S.use()
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "isaac", "results")
PR = [0, 1, 2, 3, 4, 5, 6]; NAMES = ["mpc", "vo", "dwa", "reactive", "rd", "riskhead"]
LABEL = {"mpc": "MPC", "vo": "VO", "dwa": "DWA", "reactive": "react.", "rd": "resid.", "riskhead": "risk"}
COL = {"mpc": S.PRIMARY, "vo": "#5e8fc9", "dwa": "#7fa7d6", "reactive": "#8c939b", "rd": S.OURS, "riskhead": S.ACCENT}

def Q(b, mu): return {a: (None if b["outcomes"][mu][str(a)] is None else 1 - int(b["outcomes"][mu][str(a)]["collided"])) for a in PR}
def rows(D, mu):
    out = []
    for b in D["base"]:
        if b.get("skipped"): continue
        q = Q(b, mu); vals = [v for v in q.values() if v is not None]
        if not vals or max(vals) == min(vals): continue
        out.append({"ep": b["ep"], **{n: (None if q[b["choices"][n]] is None else max(vals) - q[b["choices"][n]]) for n in NAMES}})
    return out
def cci(vals, eps, B=20000, seed=0):
    vals = np.asarray(vals, float); eps = np.asarray(eps); ue = np.unique(eps); idx = [np.flatnonzero(eps == e) for e in ue]
    rng = np.random.default_rng(seed); ms = [vals[np.concatenate([idx[p] for p in rng.integers(0, len(ue), len(ue))])].mean() for _ in range(B)]
    return vals.mean(), np.percentile(ms, 2.5), np.percentile(ms, 97.5)

fig, axes = plt.subplots(1, 2, figsize=(2.35, 1.2), sharey=True)
for ax, (f, title) in zip(axes, (("exp_a_op3b.json", "OP3b"), ("exp_a_op4.json", "OP4"))):
    D = json.load(open(os.path.join(R, f))); r1, r2 = rows(D, "mpc"), rows(D, "reactive")
    import os as _o, sys as _s; _s.path.insert(0, _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..', '..', 'scripts')); import fresh_choices; fresh_choices.apply(D)
    for i, n in enumerate(NAMES):
        m, lo, hi = cci([r[n] for r in r1 if r[n] is not None], [r["ep"] for r in r1 if r[n] is not None])
        ax.bar(i, m, 0.7, color=COL[n], zorder=3); ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], color=S.INK, lw=0.8, capsize=2, zorder=4)
        m2, _, _ = cci([r[n] for r in r2 if r[n] is not None], [r["ep"] for r in r2 if r[n] is not None])
        ax.scatter(i, m2, marker="o", s=16, facecolor="white", edgecolor=S.INK, linewidth=0.8, zorder=5)
    ax.set_xticks(range(len(NAMES))); ax.set_xticklabels([LABEL[n] for n in NAMES], fontsize=5.8, rotation=50, ha="right", rotation_mode="anchor")
    ax.set_title(f"{title}  (n={len(r1)})", fontsize=6.4, pad=2); S.tidy(ax); ax.tick_params(axis="y", labelsize=6.0, length=2, pad=1.5); ax.tick_params(axis="x", length=2, pad=1)
axes[0].set_ylabel("action regret", fontsize=6.4)
axes[0].set_ylim(0, 1.0)
fig.tight_layout(w_pad=0.4, pad=0.3); S.save(fig, "fig_regret")
