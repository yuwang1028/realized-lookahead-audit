"""Figure 1 — the law and its three mechanisms, as a vector schematic.
Output: paper/fig/mechanism.pdf/.png (single column, 3 panels).
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge, Rectangle, FancyArrowPatch

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "paper", "fig", "mechanism")
BLUE, ORANGE, RED, GREY, GREEN, INK = "#2b6cb0", "#d9822b", "#c0392b", "#8a94a6", "#177e70", "#333333"
FS = 6.4   # body font size in points


def robot(ax, x, y, yaw=0.0, r=0.30):
    ax.add_patch(Circle((x, y), r, fc="white", ec=BLUE, lw=1.6, zorder=5))
    ax.add_patch(FancyArrowPatch((x, y), (x + 1.7 * r * np.cos(yaw), y + 1.7 * r * np.sin(yaw)),
                                 arrowstyle="-|>", mutation_scale=9, color=BLUE, lw=1.4, zorder=6))


def hazard(ax, x, y, vx, vy):
    ax.add_patch(Rectangle((x - 0.22, y - 0.22), 0.44, 0.44, fc=RED, ec="none", zorder=5))
    ax.add_patch(FancyArrowPatch((x, y), (x + vx, y + vy), arrowstyle="-|>", mutation_scale=9,
                                 color=RED, lw=1.5, zorder=6))


def frame(ax, title, verdict, vcolor):
    ax.set_xlim(0, 8); ax.set_ylim(0, 6); ax.set_aspect("equal", adjustable="box"); ax.axis("off")
    ax.text(0.2, 5.55, title, fontsize=7.6, fontweight="bold", va="center", color=INK)
    ax.text(0.2, 4.95, verdict, fontsize=FS, fontweight="bold", va="center", color=vcolor)


fig, axs = plt.subplots(1, 3, figsize=(7.1, 1.85))
fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005, wspace=0.04)

# (a) evasion deficit
ax = axs[0]
frame(ax, "(a) Evasion deficit", "foresight gain +0.20 to +0.38", GREEN)
robot(ax, 2.2, 2.1)
ax.add_patch(Wedge((2.2, 2.1), 1.5, -40, 40, fc=BLUE, alpha=0.12, ec=BLUE, lw=0.9, ls="--"))
ax.text(2.2, 0.55, "maneuvering authority", color=BLUE, fontsize=FS, ha="center")
hazard(ax, 6.6, 3.9, -2.4, -1.25)
ax.text(5.1, 4.35, "fast hazard", color=RED, fontsize=FS, ha="center")
ax.text(5.6, 1.45, "hazard outruns\nthe maneuver", fontsize=FS, ha="center", color=INK)
ax.text(4.0, 0.0, "slow robots need prediction most", fontsize=FS - 0.4, ha="center",
        style="italic", color=GREY, va="bottom")

# (b) commitment x latency
ax = axs[1]
frame(ax, "(b) Commitment × decision latency", "+0.80 at 2 Hz   ·   −0.10 at 10 Hz", GREEN)
robot(ax, 1.1, 2.6)
ax.add_patch(Rectangle((1.4, 2.4), 3.9, 0.4, fc=ORANGE, alpha=0.25, ec=ORANGE, lw=0.9))
ax.text(3.35, 3.05, r"stopping distance  $v\tau + v^2/2a$", fontsize=FS, ha="center", color=ORANGE)
ax.plot([1.4, 7.0], [1.6, 1.6], color=INK, lw=0.9)
for xx in np.linspace(1.4, 7.0, 4):
    ax.plot([xx, xx], [1.42, 1.78], color=INK, lw=1.0)
ax.text(4.2, 0.55, "decision held between replans\n(latency is set by compute)", fontsize=FS, ha="center",
        color=INK, va="center")
ax.annotate("", xy=(5.3, 2.1), xytext=(1.4, 2.1), arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=1.0))
ax.text(3.35, 1.95, "momentum outruns the held decision", fontsize=FS - 0.4, ha="center", color=ORANGE, va="top")
hazard(ax, 7.0, 3.9, -0.9, -0.5)
ax.text(4.0, 4.3, "commitment alone is no niche; × latency it is the largest", fontsize=FS - 0.4,
        ha="center", color=INK)

# (c) observability — pre-registered negative
ax = axs[2]
frame(ax, "(c) Observability deficit", "gain +0.25 → −0.05  (negative)", RED)
ax.add_patch(Rectangle((0.3, 0.75), 7.4, 0.1, fc=GREY, ec="none"))
ax.add_patch(Rectangle((0.3, 4.3), 7.4, 0.1, fc=GREY, ec="none"))
ax.add_patch(Rectangle((5.4, 2.7), 1.9, 1.6, fc="#cfd6e2", ec=GREY, lw=0.9))
ax.text(6.35, 3.45, "box", fontsize=FS, ha="center", color="#555")
robot(ax, 2.0, 1.75, yaw=0.0)
ax.add_patch(Wedge((2.0, 1.75), 4.4, -43.5, 43.5, fc=BLUE, alpha=0.10, ec=BLUE, lw=0.9, ls="--"))
ax.text(3.6, 1.0, "87° field of view", color=BLUE, fontsize=FS, ha="center")
# close lateral entry: bearing 53° > 43.5°, outside the cone — the mover
# swerves around the robot at <1.2 m and leaves the view exactly then
hazard(ax, 3.7, 3.7, -0.5, -1.1)
ax.text(0.35, 3.35, "swerves out of view\nat close range", color=RED, fontsize=FS, ha="left", va="center")
ax.text(4.0, 0.0, "foresight does not substitute for field of view", fontsize=FS - 0.4, ha="center",
        style="italic", color=RED, va="bottom")

fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=220)
print("saved", OUT + ".pdf/.png")
