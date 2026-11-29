"""ICAPS Figure 1 — Same decision, different evaluation protocols.
Left: one physical decision state with the same candidate actions. Right: two
parallel evaluation timelines (2-s hold vs deployment-matched 0.5-s hold) ending
in the OP4 outcome (fraction of episode resamples ranking the freezing planner
last, as closed loop does); one line at the bottom for the OP3b limit.
Black / grey / one blue. Full width, 7.0 x 1.85 in."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch, Polygon
import figstyle as S
S.use()
INK, MUTED, LINE, GRID = S.INK, S.MUTED, S.LINE, S.GRID
BLUE = "#3a6ea8"; BLUE_L = "#c5d6ea"; GREY = "#b8bcc2"

fig = plt.figure(figsize=(7.0, 1.85))

# ---------------- left: the decision state ----------------
ax = fig.add_axes([0.012, 0.10, 0.27, 0.86]); S.blank(ax, (0, 10), (0, 7))
ax.add_patch(Rectangle((0.3, 0.6), 9.4, 5.3, facecolor="white", edgecolor=LINE, lw=0.8, zorder=1))
# corridor walls
ax.plot([0.3, 9.7], [5.9, 5.9], color=INK, lw=1.4, zorder=2); ax.plot([0.3, 9.7], [0.6, 0.6], color=INK, lw=1.4, zorder=2)
# robot
ax.add_patch(Rectangle((1.0, 2.75), 1.1, 0.8, facecolor=BLUE, edgecolor="none", zorder=4))
ax.add_patch(Polygon([(2.1, 2.75), (2.5, 3.15), (2.1, 3.55)], facecolor=BLUE, edgecolor="none", zorder=4))
ax.text(1.55, 2.45, "robot", fontsize=6.6, color=INK, ha="center", va="top")
# moving hazard crossing the corridor
ax.add_patch(Circle((6.6, 4.9), 0.36, facecolor=INK, edgecolor="none", zorder=4))
ax.add_patch(FancyArrowPatch((6.6, 4.45), (6.6, 2.4), arrowstyle="-|>", mutation_scale=7, color=INK, lw=1.0, linestyle=(0, (2.5, 2)), zorder=4))
ax.text(7.05, 4.9, "moving hazard", fontsize=6.6, color=INK, ha="left", va="center")
# candidate actions: continue (straight), divert (curve down), stop (short)
ax.add_patch(FancyArrowPatch((2.5, 3.15), (8.6, 3.15), arrowstyle="-|>", mutation_scale=7, color=BLUE, lw=1.3, zorder=3))
ax.add_patch(FancyArrowPatch((2.5, 3.15), (8.0, 1.5), arrowstyle="-|>", mutation_scale=7, color=BLUE, lw=1.3, connectionstyle="arc3,rad=0.18", zorder=3))
ax.plot([2.9], [3.15], marker="|", ms=7, color=BLUE, mew=1.6, zorder=5)
ax.text(8.75, 3.15, "continue", fontsize=6.6, color=BLUE, ha="left", va="center")
ax.text(8.15, 1.45, "divert", fontsize=6.6, color=BLUE, ha="left", va="center")
ax.text(2.9, 3.6, "stop", fontsize=6.6, color=BLUE, ha="center", va="bottom")
ax.text(5.0, 6.55, "one decision state, same candidate actions", fontsize=7.2, fontweight="bold", color=INK, ha="center", va="center")
ax.text(5.0, 0.05, "OP4: 168 states from 45 episodes", fontsize=6.3, color=MUTED, ha="center", va="bottom")

# ---------------- right: two evaluation timelines ----------------
bx = fig.add_axes([0.305, 0.10, 0.685, 0.86]); S.blank(bx, (0, 10), (0, 7))
bx.text(0.0, 6.55, "the same choice, scored under two execution protocols", fontsize=7.2, fontweight="bold", color=INK, ha="left", va="center")
T0, T1 = 0.0, 6.6            # timeline x-range (axes units); 1 s = 1 unit; shown window 6 s of a 12-s branch
def timeline(y, hold, label, sub, result, result_sub):
    # hold segment (dark solid), continuation (light dashed), tick marks each second
    bx.plot([T0, T0 + hold], [y, y], color=INK, lw=3.2, solid_capstyle="butt", zorder=4)
    bx.plot([T0 + hold, T1], [y, y], color=GREY, lw=1.6, linestyle=(0, (3, 2.2)), zorder=3)
    for t in range(0, 7): bx.plot([t, t], [y - 0.13, y + 0.13], color=LINE, lw=0.7, zorder=2)
    bx.text(T0 + hold / 2, y - 0.30, f"hold {hold:.1f} s", fontsize=6.6, color=INK, ha="center", va="top", fontweight="bold")
    bx.text(T0 + hold + 0.55, y - 0.30, "fixed continuation policy, 10 s", fontsize=6.2, color=MUTED, ha="left", va="top")
    bx.text(-0.15, y + 0.95, label, fontsize=7.4, fontweight="bold", color=INK, ha="left", va="center")
    bx.text(-0.15, y + 0.55, sub, fontsize=6.4, color=MUTED, ha="left", va="center")
    bx.text(7.0, y + 0.55, result, fontsize=12.5, fontweight="bold", color=BLUE, ha="left", va="center")
    bx.text(7.0, y - 0.18, result_sub, fontsize=6.2, color=INK, ha="left", va="center", linespacing=1.15)
    bx.add_patch(FancyArrowPatch((T1 + 0.05, y), (6.95, y), arrowstyle="-|>", mutation_scale=6, color=LINE, lw=0.8, zorder=3))
timeline(4.6, 2.0, "extended evaluation", "action held beyond the deployed replan interval", "0–9%",
         "of resamples rank the freezing\nplanner last, as in closed loop")
timeline(2.2, 0.5, "deployment-matched evaluation", "action held for the deployed 0.5-s replan interval", "65–96%",
         "of resamples rank the freezing\nplanner last, as in closed loop")
bx.text(6.75, 1.05, "s", fontsize=6.0, color=MUTED, ha="left", va="center")
for t in (0, 2, 4, 6): bx.text(t, 1.05, str(t), fontsize=6.0, color=MUTED, ha="center", va="center")
# bottom line: the limit at OP3b
bx.plot([T0, 9.9], [0.62, 0.62], color=GRID, lw=0.8)
bx.text(0.0, 0.18, "but matching deployment is not always informative: at OP3b the native 0.1-s hold leaves candidate actions\ndistinguishable in only 15–18% of states (pre-registered 20% criterion)", fontsize=6.3, color=INK, ha="left", va="center", linespacing=1.15)
S.save(fig, "fig1_protocol")
