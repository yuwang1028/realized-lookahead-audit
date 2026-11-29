"""ICAPS Figure 1 (three-panel scientific version, 2026-11-24).
A: Table 1 audit (isaac_q1_op{4,1}_A; ledger 2026-10-21): analytic MPC vs hold-aware VFH at OP2 (0.1-s hold) and OP4 (0.5-s hold),
   100 paired episodes per cell; gains -0.05 [-0.18,+0.08] and +0.77 [+0.68,+0.85] (ledger Table 1 rows).
B: P1 fresh block isaac/results/c1_p1.json (250 paired episodes): RH learned scalar-risk head, R0 CV hazard state + analytic
   geometry, S1d analytic MPC; paired difference R0-RH recomputed here by episode bootstrap (paper: +0.48 [+0.42,+0.54]).
C: P(counterfactual regret ranks the hold-aware reactive planner last), OP4, MPC continuation, collision outcome,
   episode-cluster bootstrap (20k): 7-primitive bank exp_a_op4.json (2-s hold) / exp_b_op4_native.json (native hold);
   11-primitive bank c3_bank11_op4.json (both holds). Same computation as fig1_rank.py; fresh_choices applied."""
import json, os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import figstyle as S
S.use()
INK, MUTED, LINE, GRID = S.INK, S.MUTED, S.LINE, S.GRID
BLUE, ORANGE, GREY = S.PRIMARY, S.ACCENT, "#8c939b"
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "..", "isaac", "results")
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts")); import fresh_choices
NAMES = ["mpc", "dwa", "vo", "reactive"]; PR7 = [0, 1, 2, 3, 4, 5, 6]; PR11 = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11]
def load(f): return json.load(open(os.path.join(R, f)))

# ---------- data: panel C (bootstrap ranking frequencies) ----------
def qcoll(outc, mu, pr):
    o = outc[mu]; return {a: (None if o[str(a)] is None else 1 - int(o[str(a)]["collided"])) for a in pr}
def regret_table(A, base, mu="mpc", pr=PR7):
    choices = {b["state_idx"]: b["choices"] for b in A["base"] if not b.get("skipped")}
    eps = {b["state_idx"]: b["ep"] for b in A["base"] if not b.get("skipped")}
    Rg = {n: [] for n in NAMES}; E = []
    for b in base:
        i = b["state_idx"]
        if b.get("skipped") or i not in choices: continue
        q = qcoll(b["outcomes"], mu, pr); v = [x for x in q.values() if x is not None]
        if not v or any(q[choices[i][n]] is None for n in NAMES): continue
        E.append(eps[i]); [Rg[n].append(max(v) - q[choices[i][n]]) for n in NAMES]
    return {n: np.asarray(Rg[n], float) for n in NAMES}, np.asarray(E)
def p_last(Rg, E, who="reactive", B=20000, seed=0):
    ue = np.unique(E); idx = [np.flatnonzero(E == e) for e in ue]; rng = np.random.default_rng(seed); M = np.stack([Rg[n] for n in NAMES]); c = 0
    for _ in range(B):
        sel = np.concatenate([idx[p] for p in rng.integers(0, len(ue), len(ue))]); mb = M[:, sel].mean(axis=1)
        c += all(mb[NAMES.index(who)] > mb[j] for j, n in enumerate(NAMES) if n != who)
    return c / B
def hold_view(D, hold): return [dict(b, outcomes=b["outcomes"][hold]) for b in D["base"] if not b.get("skipped")]
A4, B4, C4 = load("exp_a_op4.json"), load("exp_b_op4_native.json"), load("c3_bank11_op4.json"); fresh_choices.apply(A4)
pl = {("7", "2s"): p_last(*regret_table(A4, A4["base"])), ("7", "nat"): p_last(*regret_table(A4, B4["base"])),
      ("11", "2s"): p_last(*regret_table(C4, hold_view(C4, "2s"), pr=PR11)), ("11", "nat"): p_last(*regret_table(C4, hold_view(C4, "native"), pr=PR11))}

# ---------- data: panel B ----------
P1 = load("c1_p1.json"); rh, r0, s1 = P1["RH"]["success"], P1["R0"]["success"], P1["S1d"]["success"]
def succ_by_seed(k): return {e["seed"]: float(e["success"]) for e in P1[k]["episodes"]}
sr, sh = succ_by_seed("R0"), succ_by_seed("RH"); seeds = sorted(set(sr) & set(sh)); d = np.array([sr[s] - sh[s] for s in seeds])
rng = np.random.default_rng(0); bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)])
dlo, dhi = np.percentile(bs, [2.5, 97.5]); dpt = d.mean()

# ---------- data: panel A (Table 1 audit, ledger rows) ----------
MPC = {"OP2": 0.70, "OP4": 0.85}; VFH = {"OP2": 0.75, "OP4": 0.08}
GAIN = {"OP2": (-0.05, -0.18, 0.08), "OP4": (0.77, 0.68, 0.85)}
print("C:", {k: round(v, 3) for k, v in pl.items()}, "| B:", rh, r0, s1, f"R0-RH {dpt:+.3f} [{dlo:+.3f},{dhi:+.3f}] n={len(d)}")

# ---------- figure ----------
print("C raw:", {k: round(v, 4) for k, v in pl.items()})
fig = plt.figure(figsize=(7.0, 2.5))
def head(x, letter, title, sub, y=0.955):
    fig.text(x, y, f"{letter}  {title}", fontsize=7.6, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(x, y - 0.072, sub, fontsize=6.0, color=MUTED, ha="left", va="center")
def clean(ax):
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    ax.tick_params(length=2.5, width=0.6, pad=2)

# --- A: slope chart ---
axA = fig.add_axes([0.07, 0.25, 0.33, 0.56]); clean(axA)
head(0.012, "A", "Same physics, different planning value", "same dynamics, two deployment holds; 100 paired episodes per cell")
x = [0, 1]
axA.plot(x, [MPC["OP2"], MPC["OP4"]], "-o", color=BLUE, lw=1.6, ms=4.2, zorder=4, label="analytic MPC")
axA.plot(x, [VFH["OP2"], VFH["OP4"]], "--s", color=ORANGE, lw=1.4, ms=3.8, zorder=4, label="hold-aware reactive (VFH)")
axA.text(-0.07, MPC["OP2"] - 0.015, f"{MPC['OP2']:.2f}", color=BLUE, fontsize=7, ha="right", va="top", fontweight="bold")
axA.text(-0.07, VFH["OP2"] + 0.015, f"{VFH['OP2']:.2f}", color=ORANGE, fontsize=7, ha="right", va="bottom", fontweight="bold")
axA.text(1.07, MPC["OP4"], f"{MPC['OP4']:.2f}", color=BLUE, fontsize=7, ha="left", va="center", fontweight="bold")
axA.text(1.07, VFH["OP4"], f"{VFH['OP4']:.2f}", color=ORANGE, fontsize=7, ha="left", va="center", fontweight="bold")
xb = 1.3; axA.annotate("", (xb, MPC["OP4"]), (xb, VFH["OP4"]), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.7, shrinkA=0, shrinkB=0))
axA.text(xb + 0.05, (MPC["OP4"] + VFH["OP4"]) / 2, "+0.77\n[+0.68,\n+0.85]", fontsize=6.6, fontweight="bold", color=INK, ha="left", va="center")
axA.text(0.0, 0.1, "gain $-$0.05 [$-$0.18, +0.08]", fontsize=6.4, color=INK, ha="center", va="center")
axA.legend(loc="upper left", frameon=False, fontsize=6.4, handlelength=2.0, borderaxespad=0.0)
axA.set_xlim(-0.55, 1.75); axA.set_ylim(0, 1.1); axA.set_xticks(x); axA.set_xticklabels(["0.1 s hold\n(OP2, 10 Hz)", "0.5 s hold\n(OP4, 2 Hz)"], fontsize=6.8)
axA.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); axA.set_ylabel("closed-loop success", fontsize=6.8); axA.tick_params(axis="y", labelsize=6.3)
axA.yaxis.grid(True, color=GRID, lw=0.5); axA.set_axisbelow(True)
fig.text(0.23, 0.04, "gain vs. VFH: $-$0.05 $\\rightarrow$ +0.77;  vs. DWA / VO: +0.06 / +0.15 $\\rightarrow$ +0.38 / +0.44", fontsize=5.8, color=INK, ha="center", va="center")

# --- B: three bars ---
axB = fig.add_axes([0.495, 0.27, 0.215, 0.54]); clean(axB)
head(0.445, "B", "Prediction must become action", "closed-loop success at OP3b, by interface")
vals = [rh, r0, s1]; cols = [ORANGE, BLUE, GREY]
axB.bar([0, 1, 2], vals, color=cols, width=0.62, zorder=3)
for i, v in enumerate(vals): axB.text(i, v + 0.025, f"{v:.3f}" if v < 0.01 else f"{v:.2f}", ha="center", va="bottom", fontsize=7, fontweight="bold", color=INK)
yb = 0.66; axB.plot([0, 0, 1, 1], [yb - 0.03, yb, yb, yb - 0.03], color=INK, lw=0.7)
axB.text(0.5, yb + 0.03, f"{dpt:+.2f} [{dlo:+.2f}, {dhi:+.2f}]\npaired, 250 episodes", ha="center", va="bottom", fontsize=6.3, color=INK)
axB.set_ylim(0, 1.0); axB.set_xlim(-0.6, 2.6); axB.set_xticks([0, 1, 2])
axB.set_xticklabels(["scalar-risk\nhead\n(learned)", "CV state +\nanalytic\ngeometry", "analytic\nMPC"], fontsize=6.0)
axB.set_yticks([0, 0.5, 1.0]); axB.tick_params(axis="y", labelsize=6.3); axB.yaxis.grid(True, color=GRID, lw=0.5); axB.set_axisbelow(True)
fig.text(0.6025, 0.04, "learned residual: no detected increment", fontsize=5.9, color=MUTED, ha="center", va="center", style="italic")

# --- C: 2x2 heatmap ---
axC = fig.add_axes([0.805, 0.35, 0.165, 0.43])
head(0.728, "C", "Evaluation depends on protocol", "P(regret ranks reactive planner last), OP4")
Mx = np.array([[pl[("7", "2s")], pl[("7", "nat")]], [pl[("11", "2s")], pl[("11", "nat")]]])
cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", BLUE])
from matplotlib.patches import Rectangle
for i in range(2):
    for j in range(2):
        axC.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=cmap(float(Mx[i, j])), ec="none", lw=0, zorder=1))  # vector cells, same colours as imshow
axC.set_xlim(-0.5, 1.5); axC.set_ylim(1.5, -0.5)
for i in range(2):
    for j in range(2):
        v = Mx[i, j]; axC.text(j, i, f"{int(np.floor(v*100 + 0.5))}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white" if v > 0.5 else INK)
axC.set_xticks([0, 1]); axC.set_xticklabels(["2.0 s\neval. hold", "native\n0.5 s hold"], fontsize=6.2)
axC.set_yticks([0, 1]); axC.set_yticklabels(["7-primitive\nbank", "11-primitive\nbank"], fontsize=6.2)
axC.tick_params(which="both", length=0, pad=2); [axC.spines[s_].set_visible(False) for s_ in axC.spines]
axC.set_xticks([-0.5, 0.5, 1.5], minor=True); axC.set_yticks([-0.5, 0.5, 1.5], minor=True); axC.grid(which="minor", color="white", lw=2)
fig.text(0.8625, 0.10, "bootstrap ranking frequency (20k), not success;\nclosed-loop order unchanged in both banks;\n11-bank native regrets: all pairwise CIs include 0",
         fontsize=5.6, color=MUTED, ha="center", va="center")
for ext in ("pdf", "svg", "png"):
    fig.savefig(os.path.join(HERE, f"fig1_three.{ext}"), dpi=300)
print("wrote fig1_three.pdf/svg/png")
