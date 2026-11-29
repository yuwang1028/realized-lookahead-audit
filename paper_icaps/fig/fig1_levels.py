"""ICAPS Figure 1 — From predictive capability to realized planning value.
One pipeline, three evaluation levels (A prediction, B action selection,
C closed-loop value), two places where evaluation can mislead (gap 1,
gap 2), and the three conditions as a strip underneath. Panel B carries
one small empirical contrast (Experiment A, OP3b, MPC continuation, spread
states): action regret of residual-state vs analytic MPC vs scalar-risk.
Full width, ~7 x 2.7 in; labels >= 7 pt at print."""
import json, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Polygon
import figstyle as S
S.use()
BLUE, TEAL, ORANGE, INK, MUTED = "#2f5f9e", "#1f8a7a", "#d9532b", S.INK, S.MUTED
TINT_A, TINT_B, TINT_C = "#edf2fa", "#e9f5f2", "#fbf1ea"

# ---- data for panel B (same estimator as fig_regret.py) ----
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "isaac", "results", "exp_a_op3b.json")
D = json.load(open(R)); PR = [0, 1, 2, 3, 4, 5, 6]
def rows(D):
    out = []
    for b in D["base"]:
        if b.get("skipped"): continue
        q = {a: (None if b["outcomes"]["mpc"][str(a)] is None else 1 - int(b["outcomes"]["mpc"][str(a)]["collided"])) for a in PR}
        v = [x for x in q.values() if x is not None]
        if not v or max(v) == min(v): continue
        out.append((b["ep"], {n: max(v) - q[b["choices"][n]] for n in ("rd", "mpc", "riskhead") if q[b["choices"][n]] is not None}))
    return out
def cci(vals, eps, B=20000, seed=0):
    vals = np.asarray(vals, float); eps = np.asarray(eps); ue = np.unique(eps); idx = [np.flatnonzero(eps == e) for e in ue]
    rng = np.random.default_rng(seed); ms = [vals[np.concatenate([idx[p] for p in rng.integers(0, len(ue), len(ue))])].mean() for _ in range(B)]
    return vals.mean(), np.percentile(ms, 2.5), np.percentile(ms, 97.5)
rw = rows(D); stats = {n: cci([r[1][n] for r in rw if n in r[1]], [r[0] for r in rw if n in r[1]]) for n in ("rd", "mpc", "riskhead")}

fig = plt.figure(figsize=(7.0, 2.3))
W, G, X0, Y0, H = 0.286, 0.061, 0.012, 0.045, 0.925
def panel(x, title, tint):
    fig.add_artist(FancyBboxPatch((x, Y0), W, H, boxstyle="round,pad=0,rounding_size=0.012", transform=fig.transFigure,
                                  facecolor=tint, edgecolor=INK, lw=1.2, zorder=0, mutation_aspect=fig.get_figwidth() / fig.get_figheight()))
    fig.text(x + 0.012, Y0 + H - 0.016, title, fontsize=9.0, fontweight="bold", color=INK, va="top", ha="left")
    return fig.add_axes([x + 0.012, Y0 + 0.030, W - 0.024, H - 0.125])

# ---------------- A: prediction (two prediction–evaluation interfaces) ----------------
ax = panel(X0, "A  Prediction", TINT_A); S.blank(ax, (0, 10), (0, 10))
# scene: robot, hazard, velocity arrow
ax.add_patch(Rectangle((0.4, 5.6), 3.4, 3.9, facecolor="white", edgecolor=S.LINE, lw=0.8, zorder=1))
ax.add_patch(FancyBboxPatch((0.9, 6.9), 0.9, 0.6, boxstyle="round,pad=0,rounding_size=0.1", facecolor=S.PRIMARY_L, edgecolor=S.PRIMARY, lw=0.9, zorder=3))
ax.add_patch(Circle((3.0, 8.6), 0.28, facecolor=ORANGE, edgecolor="none", zorder=3))
S.arrow(ax, (3.0, 8.3), (2.3, 7.3), color=ORANGE, lw=1.0, dashed=True)
ax.text(2.1, 5.0, "state + hazard motion", fontsize=6.6, color=MUTED, ha="center", va="top")
# two interfaces
S.module(ax, 4.2, 7.9, 5.6, 1.5, "scalar risk head $\\rightarrow$\nlearned action score", fill="white", edge=ORANGE, fontsize=6.8, textcolor=INK)
S.module(ax, 4.2, 5.7, 5.6, 1.5, "residual hazard state $\\rightarrow$\nanalytic clearance", fill="white", edge=TEAL, fontsize=6.8, textcolor=INK)
S.arrow(ax, (3.8, 8.3), (4.2, 8.65), lw=0.9); S.arrow(ax, (3.8, 6.9), (4.2, 6.45), lw=0.9)
# both feed the same candidate bank
S.module(ax, 2.0, 1.4, 6.4, 1.9, "same action bank\n7 primitives $\\times$ fixed hold", fill="white", edge=INK, fontsize=7.2, textcolor=INK)
S.arrow(ax, (7.0, 7.9), (7.0, 7.2), lw=0.9); S.arrow(ax, (7.0, 5.7), (5.2, 3.3), lw=0.9)
ax.text(5.2, 0.35, "offline accuracy is measured here", fontsize=6.8, color=MUTED, ha="center", va="bottom")

# ---------------- B: action selection (regret contrast + protocol) ----------------
ax = panel(X0 + W + G, "B  Action selection", TINT_B)
ax.set_position([X0 + W + G + 0.040, Y0 + 0.235, 0.092, H - 0.385])
names = [("rd", "resid.\nstate", TEAL), ("mpc", "MPC", BLUE), ("riskhead", "scalar\nrisk", ORANGE)]
for i, (k, lab, col) in enumerate(names):
    m, lo, hi = stats[k]
    ax.bar(i, m, 0.62, color=col, zorder=3); ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], color=INK, lw=0.8, capsize=2.0, zorder=4)
    ax.text(i, hi + 0.025, f"{m:.2f}", fontsize=6.6, ha="center", va="bottom", color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l, _ in names], fontsize=6.2)
ax.set_ylim(0, 0.68); ax.set_yticks([0, 0.2, 0.4, 0.6]); ax.tick_params(axis="y", labelsize=6.2)
ax.set_ylabel("action regret", fontsize=6.8, labelpad=1.5); S.tidy(ax)
ax.set_title("OP3b regret,\n2-s hold", fontsize=6.9, color=INK, pad=2)
# right: protocol sensitivity (Experiment B, OP4) — fraction of episode resamples ranking the
# freezing hold-aware reactive planner last, as closed loop does; filled = MPC continuation,
# hollow = reactive continuation (collision outcome).
PL = {"2-s hold": (0.01, 0.00), "deployed 0.5-s hold": (0.90, 0.65)}
ax2 = fig.add_axes([X0 + W + G + 0.168, Y0 + 0.235, 0.106, H - 0.385])
for j, (lab, (f1, f2)) in enumerate(PL.items()):
    y = 1 - j
    ax2.plot([0, 1], [y, y], color=S.LINE, lw=0.6, zorder=1); ax2.text(0.0, y + 0.22, lab, fontsize=6.9, color=INK, ha="left", va="bottom", fontweight="bold")
    ax2.plot([f1], [y], "o", ms=6.5, color=BLUE, zorder=3); ax2.plot([f2], [y], "o", ms=6.5, mfc="white", mec=BLUE, mew=1.1, zorder=3)
ax2.set_xlim(-0.08, 1.08); ax2.set_ylim(-0.5, 1.75); ax2.set_yticks([])
ax2.set_xticks([0, 0.5, 1]); ax2.set_xticklabels(["0", "0.5", "1"], fontsize=6.6); ax2.tick_params(axis="y", length=0, pad=1.5)
ax2.set_xlabel("fraction of resamples", fontsize=6.8, labelpad=1.0, color=INK); S.tidy(ax2)
ax2.set_title("OP4: freezing planner\nranked last", fontsize=6.9, color=INK, pad=2)
fig.text(X0 + W + G + W / 2, Y0 + 0.012, "counterfactual branches in the real physics\n$\\bullet$ MPC / $\\circ$ reactive continuation", fontsize=6.0, color=MUTED, ha="center", va="bottom", linespacing=1.1)

# ---------------- C: closed-loop value (timeline) ----------------
ax = panel(X0 + 2 * (W + G), "C  Closed-loop value", TINT_C); S.blank(ax, (0, 10), (0, 10))
ax.plot([0.6, 9.4], [7.0, 7.0], color=S.LINE, lw=1.0); ax.plot([0.6, 9.4], [2.6, 2.6], color=S.LINE, lw=1.0)
for y in (7.0, 2.6):
    for xx in np.linspace(0.6, 9.4, 9): ax.plot([xx, xx], [y - 0.18, y + 0.18], color=S.LINE, lw=0.8)
ax.text(0.6, 7.45, "decision 1", fontsize=6.4, color=MUTED, ha="left", va="bottom")
ax.text(9.4, 7.45, "goal / timeout", fontsize=6.4, color=MUTED, ha="right", va="bottom")
# row 1: safe single decision, stalls
ax.add_patch(Circle((1.7, 7.0), 0.28, facecolor=TEAL, edgecolor="none", zorder=3)); ax.text(1.7, 6.2, "safe (stop)", fontsize=6.4, color=TEAL, ha="center", va="top")
for xx in (3.9, 6.1): ax.add_patch(Circle((xx, 7.0), 0.28, facecolor=TEAL, edgecolor="none", zorder=3))
ax.add_patch(Rectangle((7.9, 6.65), 1.5, 0.7, facecolor=ORANGE, edgecolor="none", zorder=3)); ax.text(8.65, 6.2, "no progress", fontsize=6.4, color=ORANGE, ha="center", va="top")
ax.text(0.6, 8.75, "low per-decision regret, task failed", fontsize=7.0, color=ORANGE, ha="left", va="bottom", fontweight="bold")
# row 2: replanned, progresses
ax.add_patch(Circle((1.7, 2.6), 0.28, facecolor=BLUE, edgecolor="none", zorder=3)); ax.text(1.7, 1.8, "divert", fontsize=6.4, color=BLUE, ha="center", va="top")
for xx in (3.9, 6.1): ax.add_patch(Circle((xx, 2.6), 0.28, facecolor=BLUE, edgecolor="none", zorder=3))
ax.add_patch(Polygon([(8.5, 2.2), (9.3, 2.6), (8.5, 3.0)], facecolor=BLUE, edgecolor="none", zorder=3)); ax.text(8.65, 1.8, "goal", fontsize=6.4, color=BLUE, ha="center", va="top")
ax.text(0.6, 4.35, "repeated decisions, task succeeded", fontsize=7.0, color=BLUE, ha="left", va="bottom", fontweight="bold")
ax.text(5.0, -0.1, "success · collision · timeout · progress", fontsize=6.6, color=MUTED, ha="center", va="bottom")

# ---------------- arrows and gap callouts ----------------
for i in range(2):
    xa = X0 + (i + 1) * W + i * G
    S.block_arrow(fig, xa + 0.004, xa + G - 0.004, Y0 + H * 0.55, width=0.06, color=INK)
def gap(xc, y, title, body):
    fig.text(xc, y, title, fontsize=7.2, fontweight="bold", color=ORANGE, ha="center", va="top")
    fig.text(xc, y - 0.050, body, fontsize=5.9, color=INK, ha="center", va="top", linespacing=1.1)
gap(X0 + W + G / 2, Y0 + H * 0.55 - 0.065, "gap 1", "similar\noffline loss,\ndifferent\nactions")
gap(X0 + 2 * W + 1.5 * G, Y0 + H * 0.55 - 0.065, "gap 2", "safe\ndecision $\\neq$\nsuccessful\nplan")

S.save(fig, "fig1_levels")
