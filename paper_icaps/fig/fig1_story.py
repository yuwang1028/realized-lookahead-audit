"""ICAPS Figure 1 (story): a physical scene plus three data panels — where predictive value is lost.
Panel A: Table 1 (isaac_q1_op{4,1}_A audit; ledger 2026-10-21), MPC vs hold-aware VFH at OP2 (10 Hz) and OP4 (2 Hz).
Panel B: P1 fresh block (isaac/results/c1_p1.json): RH scalar-risk head, R0 CV + geometry, S1d analytic MPC.
Panel C: P(reactive last) from exp_b_op4_native.json (7 primitives) and c3_bank11_op4.json (11 primitives), MPC continuation,
collision outcome, episode-cluster bootstrap — same computation as fig1_rank.py."""
import json, os, sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch
import figstyle as S
S.use()
INK, MUTED, LINE, GRID = S.INK, S.MUTED, S.LINE, S.GRID
BLUE, ORANGE, GREEN, LBLUE, GREY = S.PRIMARY, S.ACCENT, S.GREEN, S.PRIMARY_L, "#9aa0a6"
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "..", "isaac", "results")
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts")); import fresh_choices
NAMES = ["mpc", "dwa", "vo", "reactive"]
def load(f): return json.load(open(os.path.join(R, f)))
def p_last(A, base, pr, mu="mpc", B=20000, seed=0):
    choices = {b["state_idx"]: b["choices"] for b in A["base"] if not b.get("skipped")}; eps = {b["state_idx"]: b["ep"] for b in A["base"] if not b.get("skipped")}
    Rg = {n: [] for n in NAMES}; E = []
    for b in base:
        i = b["state_idx"]
        if b.get("skipped") or i not in choices: continue
        o = b["outcomes"][mu]; q = {a: (None if o[str(a)] is None else 1 - int(o[str(a)]["collided"])) for a in pr}; v = [x for x in q.values() if x is not None]
        if not v or any(q[choices[i][n]] is None for n in NAMES): continue
        E.append(eps[i]); [Rg[n].append(max(v) - q[choices[i][n]]) for n in NAMES]
    E = np.asarray(E); M = np.stack([np.asarray(Rg[n], float) for n in NAMES]); ue = np.unique(E); idx = [np.flatnonzero(E == e) for e in ue]
    rng = np.random.default_rng(seed); k = NAMES.index("reactive"); c = 0
    for _ in range(B):
        sel = np.concatenate([idx[p] for p in rng.integers(0, len(ue), len(ue))]); mb = M[:, sel].mean(axis=1); c += all(mb[k] > mb[j] for j in range(4) if j != k)
    return c / B
A4, B4, C4 = load("exp_a_op4.json"), load("exp_b_op4_native.json"), load("c3_bank11_op4.json")
fresh_choices.apply(A4)
pl7 = p_last(A4, B4["base"], [0, 1, 2, 3, 4, 5, 6])
pl11 = p_last(C4, [dict(b, outcomes=b["outcomes"]["native"]) for b in C4["base"] if not b.get("skipped")], [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11])
P1 = load("c1_p1.json"); rh, r0, s1 = P1["RH"]["success"], P1["R0"]["success"], P1["S1d"]["success"]
MPC = {"OP2": 0.70, "OP4": 0.85}; REACT = {"OP2": 0.75, "OP4": 0.08}   # Table 1 (100 paired episodes per cell)
print("P(last) 7:", pl7, "11:", pl11, "| P1:", rh, r0, s1)


from matplotlib.patches import Rectangle, Circle, FancyBboxPatch, FancyArrowPatch, Polygon

from matplotlib.patches import Rectangle, Circle, Ellipse, FancyBboxPatch, FancyArrowPatch, Polygon
fig = plt.figure(figsize=(7.0, 2.2)); ASP = 2.2 / 7.0
fig.text(0.01, 0.965, "Where does predictive value get lost?", fontsize=9.6, fontweight="bold", color=INK, va="center")
fig.text(0.01, 0.905, "three failure points between a prediction and physical success, each measured in this paper", fontsize=6.6, color=MUTED, va="center")

# ---------------- left: top-down schematic of the funnel ----------------
ax = fig.add_axes([0.005, 0.09, 0.475, 0.76]); ax.set_xlim(0, 10); ax.set_ylim(-0.3, 4.3); ax.set_aspect("equal"); ax.axis("off")
WALL = "#d7dadf"; BOX = "#c3c7cc"
ax.add_patch(Rectangle((0, 3.9), 10, 0.4, fc=WALL, ec="none")); ax.add_patch(Rectangle((0, -0.3), 10, 0.4, fc=WALL, ec="none"))
ax.add_patch(Rectangle((6.2, 0.1), 1.3, 1.15, fc=BOX, ec="none")); ax.add_patch(Rectangle((6.2, 2.75), 1.3, 1.15, fc=BOX, ec="none"))
ax.text(6.85, 0.65, "box", fontsize=5.4, color="white", ha="center", va="center"); ax.text(6.85, 3.32, "box", fontsize=5.4, color="white", ha="center", va="center")
ax.text(6.85, 2.7, "1.5 m gap", fontsize=5.2, color=MUTED, ha="center", va="top")
# robot
ax.add_patch(FancyBboxPatch((1.2, 1.62), 0.9, 0.76, boxstyle="round,pad=0,rounding_size=0.12", fc=BLUE, ec="none"))
ax.add_patch(Polygon([[2.1, 1.75], [2.4, 2.0], [2.1, 2.25]], closed=True, fc=BLUE, ec="none"))
ax.text(1.65, 1.35, "robot, 1.8 m/s", fontsize=5.8, color=BLUE, ha="center", va="top")
# hazard coming through the gap toward the robot
ax.add_patch(Circle((8.9, 2.0), 0.32, fc=ORANGE, ec="none")); ax.add_patch(FancyArrowPatch((8.5, 2.0), (7.2, 2.0), arrowstyle="-|>", mutation_scale=8, color=ORANGE, lw=1.2, linestyle=(0, (2, 1.5))))
ax.text(8.9, 2.5, "moving\nhazard", fontsize=5.8, color=ORANGE, ha="center", va="bottom", linespacing=1.0)
# reactive future: holds forward for 0.5 s, meets the hazard in the gap
ax.plot([2.4, 4.2], [2.0, 2.0], color=ORANGE, lw=3.0, solid_capstyle="butt"); ax.plot([4.2, 6.5], [2.0, 2.0], color=ORANGE, lw=1.4, linestyle=(0, (3, 2)))
for k in range(8):
    a = k * np.pi / 4 + np.pi / 8; ax.plot([6.75 + 0.16 * np.cos(a), 6.75 + 0.40 * np.cos(a)], [2.0 + 0.16 * np.sin(a), 2.0 + 0.40 * np.sin(a)], color=ORANGE, lw=1.2)
ax.text(4.2, 2.3, "reactive: keeps 'forward' and meets it", fontsize=5.6, color=ORANGE, ha="center", va="bottom")
# lookahead future: brakes early, lets the hazard pass, then goes through
ax.plot([2.4, 3.3], [1.6, 1.5], color=BLUE, lw=3.0, solid_capstyle="butt")
ax.plot([3.3, 4.2, 9.3], [1.5, 1.45, 1.45], color=BLUE, lw=1.4, linestyle=(0, (3, 2)))
ax.add_patch(Polygon([[9.3, 1.2], [9.65, 1.45], [9.3, 1.7]], closed=True, fc=BLUE, ec="none"))
ax.text(3.9, 1.25, "lookahead: brakes, lets it pass, then goes through", fontsize=5.6, color=BLUE, ha="left", va="top")
# hold bracket
ax.annotate("", xy=(2.4, 3.3), xytext=(4.2, 3.3), arrowprops=dict(arrowstyle="|-|", color=INK, lw=0.8, mutation_scale=3))
ax.text(3.3, 3.4, "one action, held 0.5 s (2 Hz)", fontsize=5.8, color=INK, ha="center", va="bottom")
fig.text(0.2425, 0.045, "Isaac Sim funnel, top view (schematic: trajectories illustrative, every number measured)", fontsize=5.6, color=MUTED, ha="center", va="center")

# ---------------- right: three story cards ----------------
cards = [
    ("1", "Foresight pays only once\nthe robot must commit", "$-$0.05 $\\rightarrow$ +0.77",
     "lookahead gain over reactive control\nwhen one decision is held 0.1 s vs. 0.5 s,\nsame physics, 100 paired episodes per cell"),
    ("2", "A better forecast is not\na better action", f"{rh:.2f} $\\rightarrow$ {r0:.2f}",
     "closed-loop success through one selector: a learned\nscalar-risk head vs. constant-velocity prediction\nscored by its own geometry; residual adds nothing"),
    ("3", "Offline scores can flip\non the same planner", f"{pl7*100:.0f}% $\\rightarrow$ {pl11*100:.0f}%",
     "how often offline regret ranks the closed-loop-\nworst planner last, 7 vs. 11 candidate actions;\nclosed-loop order unchanged, regrets not separated"),
]
X, W = 0.505, 0.49; H = 0.262; Y0 = 0.60
for i, (num, title, big, sub) in enumerate(cards):
    y = Y0 - i * (H + 0.012)
    fig.add_artist(FancyBboxPatch((X, y), W, H, boxstyle="round,pad=0,rounding_size=0.01", transform=fig.transFigure, fc=S.TINT["grey"], ec="none", zorder=-2))
    fig.add_artist(Ellipse((X + 0.02, y + H / 2), 0.052 * ASP, 0.052, transform=fig.transFigure, fc=INK, ec="none", zorder=-1))
    fig.text(X + 0.02, y + H / 2, num, fontsize=6.6, fontweight="bold", color="white", ha="center", va="center")
    fig.text(X + 0.045, y + H / 2, big, fontsize=10.5, fontweight="bold", color=BLUE if i == 0 else INK, ha="left", va="center")
    fig.text(X + 0.225, y + H - 0.07, title, fontsize=7.0, fontweight="bold", color=INK, va="center", linespacing=1.05)
    fig.text(X + 0.225, y + 0.07, sub, fontsize=5.3, color=MUTED, va="center", linespacing=1.15)
S.save(fig, "fig1_story")
