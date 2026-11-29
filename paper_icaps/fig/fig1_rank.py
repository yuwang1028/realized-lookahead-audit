"""ICAPS Figure 1 — the evaluation protocol changes the ranking (OP4) and the
discriminability (OP3b). Panel A: bump chart of the four analytic planners'
rank under closed-loop success, action regret with a 2-s hold, and action
regret with the deployed 0.5-s hold (MPC continuation, collision outcome);
annotation = fraction of episode-cluster resamples ranking the freezing
planner last. Panel B: fraction of decision states whose candidate actions
differ in collision outcome, per operating point and hold, against the
pre-registered 20% criterion. All numbers computed from the result files."""
import json, os
import numpy as np
import matplotlib.pyplot as plt
import figstyle as S
S.use()
INK, MUTED, LINE, GRID = S.INK, S.MUTED, S.LINE, S.GRID
BLUE = "#3a6ea8"; GREY = "#9aa0a6"; LGREY = "#c9cdd2"
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "isaac", "results")
PR = [0, 1, 2, 3, 4, 5, 6]
CL = {"mpc": 0.85, "dwa": 0.47, "vo": 0.41, "reactive": 0.08}
NAMES = ["mpc", "dwa", "vo", "reactive"]
LABEL = {"mpc": "MPC", "dwa": "DWA", "vo": "VO", "reactive": "freezing reactive"}

def load(f): return json.load(open(os.path.join(R, f)))
PR11 = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11]
def qcoll(outc, mu, pr=PR):
    o = outc[mu]; return {a: (None if o[str(a)] is None else 1 - int(o[str(a)]["collided"])) for a in pr}
def regret_table(A, base, mu="mpc", pr=PR):
    """per-state regret for each named planner over states with valid outcomes and choices (tau-script convention)."""
    choices = {b["state_idx"]: b["choices"] for b in A["base"] if not b.get("skipped")}
    eps = {b["state_idx"]: b["ep"] for b in A["base"] if not b.get("skipped")}
    Rg = {n: [] for n in NAMES}; E = []; spread = 0; nst = 0
    for b in base:
        i = b["state_idx"]
        if b.get("skipped") or i not in choices: continue
        q = qcoll(b["outcomes"], mu, pr); v = [x for x in q.values() if x is not None]
        if not v: continue
        nst += 1; spread += (max(v) > min(v))
        if any(q[choices[i][n]] is None for n in NAMES): continue
        E.append(eps[i])
        for n in NAMES: Rg[n].append(max(v) - q[choices[i][n]])
    return {n: np.asarray(Rg[n], float) for n in NAMES}, np.asarray(E), spread / nst, nst
def p_last(Rg, E, who="reactive", B=20000, seed=0):
    ue = np.unique(E); idx = [np.flatnonzero(E == e) for e in ue]; rng = np.random.default_rng(seed); M = np.stack([Rg[n] for n in NAMES]); c = 0
    for _ in range(B):
        sel = np.concatenate([idx[p] for p in rng.integers(0, len(ue), len(ue))]); mb = M[:, sel].mean(axis=1)
        c += all(mb[NAMES.index(who)] > mb[j] for j, n in enumerate(NAMES) if n != who)
    return c / B
def spread_frac(A, base, mu="mpc", pr=PR):
    sp = n = 0
    for b in base:
        if b.get("skipped"): continue
        q = qcoll(b["outcomes"], mu, pr); v = [x for x in q.values() if x is not None]
        if not v: continue
        n += 1; sp += (max(v) > min(v))
    return sp / n, n

A4, B4 = load("exp_a_op4.json"), load("exp_b_op4_native.json")
A3, B3 = load("exp_a_op3b.json"), load("exp_b_op3b_native.json")
import os as _o, sys as _s; _s.path.insert(0, _o.path.join(_o.path.dirname(_o.path.abspath(__file__)), '..', '..', 'scripts')); import fresh_choices; print("fresh:", fresh_choices.apply(A4), fresh_choices.apply(A3))
R2, E2, _, n2 = regret_table(A4, A4["base"]); R5, E5, _, n5 = regret_table(A4, B4["base"])
m2 = {n: R2[n].mean() for n in NAMES}; m5 = {n: R5[n].mean() for n in NAMES}
pl2, pl5 = p_last(R2, E2), p_last(R5, E5)
# 11-primitive bank re-run (C3-B, registered 2026-11-20): planners re-run closed-loop and re-choosing on the denser bank
C4, C3b, CCL = load("c3_bank11_op4.json"), load("c3_bank11_op3b.json"), load("c3_bank11_cl_op4.json")
CL11 = {n: CCL["cells"][n]["success"] for n in NAMES}
def hold_view(D, hold): return [dict(b, outcomes=b["outcomes"][hold]) for b in D["base"] if not b.get("skipped")]
R2b, E2b, _, _ = regret_table(C4, hold_view(C4, "2s"), pr=PR11); R5b, E5b, _, _ = regret_table(C4, hold_view(C4, "native"), pr=PR11)
m2b = {n: R2b[n].mean() for n in NAMES}; m5b = {n: R5b[n].mean() for n in NAMES}; pl2b, pl5b = p_last(R2b, E2b), p_last(R5b, E5b)
sp = {"OP3b, 2-s hold": spread_frac(A3, A3["base"]), "OP3b, native 0.1-s hold": spread_frac(A3, B3["base"]),
      "OP3b, native, 11 prims": spread_frac(C3b, hold_view(C3b, "native"), pr=PR11),
      "OP4, 2-s hold": spread_frac(A4, A4["base"]), "OP4, native 0.5-s hold": spread_frac(A4, B4["base"]),
      "OP4, native, 11 prims": spread_frac(C4, hold_view(C4, "native"), pr=PR11)}
print("11-bank closed loop:", {n: round(CL11[n], 2) for n in NAMES}); print("11-bank regret 2-s:", {n: round(m2b[n], 3) for n in NAMES}, "0.5-s:", {n: round(m5b[n], 3) for n in NAMES}, "P(last)", pl2b, pl5b)
print("regret 2-s:", {n: round(m2[n], 3) for n in NAMES}, "n", len(E2)); print("regret 0.5-s:", {n: round(m5[n], 3) for n in NAMES}, "n", len(E5))
print("P(reactive last): 2-s", pl2, "0.5-s", pl5); print("spread:", {k: (round(v[0], 3), v[1]) for k, v in sp.items()})

def ranks(score, higher_better):
    order = sorted(NAMES, key=lambda n: -score[n] if higher_better else score[n]); return {n: order.index(n) + 1 for n in NAMES}
assert ranks(CL11, True) == ranks(CL, True), "closed-loop order differs between banks"
rk = [ranks(m2, False), ranks(m5, False), ranks(CL, True), ranks(m2b, False), ranks(m5b, False)]
val = [m2, m5, CL, m2b, m5b]; NC = 5; CLC = 2
pl = [pl2, pl5, None, pl2b, pl5b]

fig = plt.figure(figsize=(7.0, 1.95))
# ---------------- A: bump chart ----------------
ax = fig.add_axes([0.02, 0.09, 0.665, 0.70]); ax.set_xlim(-1.25, 4.6); ax.set_ylim(4.95, -1.05); ax.axis("off")
cols = ["2-s hold", "deployed\n0.5-s hold", "closed-loop\nsuccess", "2-s hold", "deployed\n0.5-s hold"]
for j, c in enumerate(cols):
    ax.text(j, 0.42, c, fontsize=7.0, fontweight="bold" if j == CLC else "normal", color=INK, ha="center", va="bottom", linespacing=1.05)
    ax.plot([j, j], [0.9, 4.25], color=GRID, lw=0.8, zorder=0)
for (x0, x1, t) in ((0, 1, "action regret, 7-primitive bank"), (3, 4, "action regret, 11-primitive bank (planners re-run)")):
    ax.text((x0 + x1) / 2, -0.78, t, fontsize=6.8, color=MUTED, ha="center", va="center")
    ax.plot([x0 - 0.35, x1 + 0.35], [-0.52, -0.52], color=LINE, lw=0.6)
ax.axvspan(CLC - 0.42, CLC + 0.42, ymin=0.0, ymax=1.0, color="#f1f3f5", zorder=-1)
for n in NAMES:
    y = [rk[k][n] for k in range(NC)]; focal = n == "reactive"
    ax.plot(list(range(NC)), y, color=BLUE if focal else LGREY, lw=2.4 if focal else 1.3, zorder=3 if focal else 2, solid_capstyle="round")
    for j in range(NC):
        ax.plot(j, y[j], "o", ms=6 if focal else 4.5, color=BLUE if focal else GREY, mec="white", mew=0.8, zorder=4)
        ax.text(j + 0.09, y[j], f"{val[j][n]:.2f}", fontsize=6.6, color=BLUE if focal else MUTED, ha="left", va="center", zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.text(-0.12, y[0], LABEL[n], fontsize=7.1, color=BLUE if focal else INK, ha="right", va="center", fontweight="bold" if focal else "normal")
for j in range(NC):
    t = "last (reference)" if j == CLC else f"last in {pl[j]*100:.0f}%"
    ax.text(j, 4.5, t, fontsize=6.5, color=BLUE, ha="center", va="top", linespacing=1.1)
fig.text(0.02, 0.955, "A   OP4: where the freezing planner ranks depends on the hold and on the candidate bank", fontsize=7.4, fontweight="bold", color=INK, ha="left", va="center")
fig.text(0.02, 0.895, "four analytic planners; MPC continuation, collision outcome, 168 states; point-estimate ranks; closed-loop order identical under both banks", fontsize=6.6, color=MUTED, ha="left", va="center")

# ---------------- B: discriminability ----------------
bx = fig.add_axes([0.825, 0.15, 0.165, 0.66]); keys = list(sp)
for i, k in enumerate(keys):
    f, n = sp[k]; y = len(keys) - 1 - i; native = "native" in k
    bx.plot([0, f], [y, y], color=BLUE if native else LGREY, lw=5, solid_capstyle="butt", zorder=2)
    bx.text(max(f, 0.20) + 0.025, y, f"{f*100:.0f}%", fontsize=6.6, color=BLUE if native else MUTED, ha="left", va="center")
bx.axvline(0.20, color=INK, lw=0.8, linestyle=(0, (3, 2)), zorder=3)
bx.set_yticks(range(len(keys))); bx.set_yticklabels([k for k in keys[::-1]], fontsize=6.5)
bx.set_xlim(0, 1.0); bx.set_ylim(-0.6, len(keys) - 0.4); bx.set_xticks([0, 0.5, 1]); bx.set_xticklabels(["0", "50%", "100%"], fontsize=6.7)
bx.set_xlabel("states whose candidates differ in outcome\ndashed: pre-registered 20% criterion", fontsize=6.6, labelpad=1.5, linespacing=1.05); S.tidy(bx, grid_axis="x"); bx.tick_params(axis="y", length=0)
fig.text(0.715, 0.955, "B   matching deployment can leave\n      nothing to discriminate", fontsize=7.4, fontweight="bold", color=INK, ha="left", va="center")
S.save(fig, "fig1_rank")
