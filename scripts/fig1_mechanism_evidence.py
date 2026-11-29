"""Figure 1 — mechanism + evidence, one question in three conditions.
Row 1: schematics. Row 2: evidence (Isaac same-seed trajectories; the
chase-cam render + robot depth view; the Jetson HIL bars). Long
explanations live in the LaTeX caption; the figure keeps key numbers only.
Output: paper/fig/fig1.pdf/.svg/.png
Usage: python scripts/fig1_mechanism_evidence.py <dir with funnel_closeup.png, robot_depth_view.png>
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge, Rectangle, FancyArrowPatch
from PIL import Image, ImageEnhance

SRC = sys.argv[1] if len(sys.argv) > 1 else "."
HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "paper", "fig", "fig1")
BLUE, GREEN, RED, ORANGE, GREY, INK = "#2b6cb0", "#177e70", "#c0392b", "#d9822b", "#8a94a6", "#333333"
FS = 7.0          # body labels
FN = 6.8          # key numbers
import matplotlib.patheffects as pe
STROKE = [pe.withStroke(linewidth=1.6, foreground="black")]

fig = plt.figure(figsize=(7.1, 2.8))
gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.86], left=0.005, right=0.995,
                      top=0.875, bottom=0.01, wspace=0.05, hspace=0.10)
fig.text(0.5, 0.975, "Foresight can pay when future consequences outpace correction, critical hazards are observable,",
         ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK)
fig.text(0.5, 0.935, "and predictive computation is allocated effectively.",
         ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK)


def robot(ax, x, y, yaw=0.0, r=0.28, color=BLUE):
    ax.add_patch(Circle((x, y), r, fc="white", ec=color, lw=1.5, zorder=6))
    ax.add_patch(FancyArrowPatch((x, y), (x + 1.7 * r * np.cos(yaw), y + 1.7 * r * np.sin(yaw)),
                                 arrowstyle="-|>", mutation_scale=8, color=color, lw=1.3, zorder=7))


def hazard(ax, x, y, vx=0, vy=0, s=0.4):
    ax.add_patch(Rectangle((x - s / 2, y - s / 2), s, s, fc=RED, ec="none", zorder=6))
    if vx or vy:
        ax.add_patch(FancyArrowPatch((x, y), (x + vx, y + vy), arrowstyle="-|>", mutation_scale=8,
                                     color=RED, lw=1.3, zorder=7))


def frame(ax, title):
    ax.set_xlim(0, 8); ax.set_ylim(0, 5); ax.set_aspect("equal", adjustable="box"); ax.axis("off")
    ax.text(0.15, 4.72, title, fontsize=7.4, fontweight="bold", color=INK, va="center")


# ---------- (A) reactive too late, predictive early ----------
ax = fig.add_subplot(gs[0, 0]); frame(ax, "(A) Is foresight physically valuable?")
ax.add_patch(Rectangle((0.3, 0.9), 7.4, 0.08, fc=GREY, ec="none"))
ax.add_patch(Rectangle((0.3, 4.1), 7.4, 0.08, fc=GREY, ec="none"))
for xx in np.linspace(0.8, 6.8, 5):
    ax.plot([xx, xx], [0.5, 0.75], color=INK, lw=0.8)
ax.plot([0.8, 6.8], [0.63, 0.63], color=INK, lw=0.7)
ax.text(3.8, 0.12, "decisions held between replans", fontsize=FS - 0.5, ha="center", color=INK)
hazard(ax, 6.15, 3.55, 0.0, -0.95)
ax.text(6.55, 3.5, "fast\nhazard", fontsize=FS - 0.8, color=RED, va="center")
ax.plot([1.2, 4.9], [2.5, 2.5], color=ORANGE, lw=1.6)
ax.add_patch(Rectangle((4.9, 2.32), 1.1, 0.36, fc=ORANGE, alpha=0.3, ec=ORANGE, lw=0.8))
ax.text(5.45, 2.05, "stopping distance", fontsize=FS - 0.8, ha="center", color=ORANGE, va="top")
ax.text(6.15, 2.5, "✕", fontsize=9, color=RED, ha="center", va="center", fontweight="bold")
ax.text(1.0, 3.2, "reactive: sees late, brakes", fontsize=FS - 0.7, color=ORANGE)
t = np.linspace(0, 1, 60)
xs = 1.2 + 5.8 * t
ys = 2.5 - 0.95 * np.clip(np.sin(np.pi * (t - 0.15) / 0.85), 0, 1)
ax.plot(xs, ys, color=GREEN, lw=1.6)
ax.text(2.0, 1.15, "predictive: diverts a decision earlier", fontsize=FS - 0.3, color=GREEN)
robot(ax, 1.2, 2.5)

# ---------- (B) 87° vs 180° at the funnel ----------
ax = fig.add_subplot(gs[0, 1]); frame(ax, "(B) Is the critical hazard observable?")
ax.add_patch(Rectangle((0.3, 0.9), 7.4, 0.08, fc=GREY, ec="none"))
ax.add_patch(Rectangle((0.3, 4.1), 7.4, 0.08, fc=GREY, ec="none"))
ax.add_patch(Rectangle((5.2, 2.6), 1.9, 1.5, fc="#cfd6e2", ec=GREY, lw=0.8))
ax.text(6.15, 3.3, "box", fontsize=FS - 0.5, ha="center", color="#555")
clip = Rectangle((0.3, 0.98), 7.4, 3.12, transform=ax.transData, fc="none", ec="none")
ax.add_patch(clip)
w180 = Wedge((2.0, 1.9), 3.4, -90, 90, fc=GREEN, alpha=0.10, ec=GREEN, lw=0.9, ls=":")
w87 = Wedge((2.0, 1.9), 3.4, -43.5, 43.5, fc=BLUE, alpha=0.18, ec=BLUE, lw=1.0, hatch="///")
for w in (w180, w87):
    ax.add_patch(w); w.set_clip_path(clip)
robot(ax, 2.0, 1.9)
hazard(ax, 3.4, 3.5, -0.5, -1.0)
ax.text(3.75, 3.5, "mover", fontsize=FS - 0.6, color=RED, va="center")
ax.text(4.3, 1.25, "87° view", fontsize=FS - 0.3, color=BLUE)
ax.text(0.35, 3.75, "180°: lateral\nsector visible", fontsize=FS - 0.3, color=GREEN, va="center")
ax.text(4.0, 0.2, "the funnel: robot and movers share one gap", fontsize=FS - 0.6, ha="center", color=INK)

# ---------- (C) K=1@10Hz vs K=2@5Hz ----------
ax = fig.add_subplot(gs[0, 2]); frame(ax, "(C) Is foresight affordable?")
ax.text(4.0, 4.15, "fixed budget  C ≈ K · f", fontsize=FS, ha="center", color=INK)
for row, (label, K, step, col) in enumerate((("K=1 @ 10 Hz: one model, every step", 1, 1, ORANGE),
                                            ("K=2 @ 5 Hz: two models, every 2nd step", 2, 2, GREEN))):
    y0 = 2.95 - row * 1.55
    ax.text(0.3, y0 + 0.55, label, fontsize=FS - 0.6, color=col, fontweight="bold")
    for i, xx in enumerate(np.linspace(0.6, 7.4, 9)):
        if i % step == 0:
            for k in range(K):
                ax.add_patch(Circle((xx, y0 - 0.18 * k + 0.09 * (K - 1)), 0.17, fc=col, ec="white", lw=0.5, zorder=5))
        else:
            ax.plot([xx, xx], [y0 - 0.12, y0 + 0.12], color=GREY, lw=0.8)
    ax.plot([0.6, 7.4], [y0, y0], color=GREY, lw=0.7, zorder=1)
ax.text(4.0, 0.2, "● rollout    | held decision", fontsize=FS - 0.6, ha="center", color=INK, va="bottom")
ax.text(4.0, 4.5, "(given a fixed model set)", fontsize=FS - 1.0, ha="center", color=GREY, style="italic")


# ---------- evidence row ----------
def ev_frame(ax, title):
    ax.set_xlim(0, 8); ax.set_ylim(0, 4); ax.axis("off")
    ax.text(0.15, 3.78, title, fontsize=7.0, fontweight="bold", color=INK, va="center")


# (A') Isaac Sim, same seed, reactive vs MPC trajectories (top view)
ax = fig.add_subplot(gs[1, 0]); ev_frame(ax, "Isaac Sim, 2 Hz commitment, same seed")
p = os.path.join(HERE, "..", "paper", "fig", "isaac_op4_traj_clean.png")
if os.path.exists(p):
    im = Image.open(p).convert("RGB"); w, h = im.size
    W = 7.9; H = W / (w / h); x0, y1 = 0.05, 3.45
    ax.imshow(im, extent=(x0, x0 + W, y1 - H, y1), aspect="auto", zorder=2)
    cx, cy = x0 + 0.43 * W, y1 - 0.51 * H          # collision mark in the plot
    sx, sy = x0 + 0.905 * W, y1 - 0.50 * H         # goal star
    ax.annotate("reactive: collision, 7 s", (cx, cy), xytext=(0.3, cy - 1.3), fontsize=FS - 0.7,
                color=ORANGE, arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=0.8, shrinkB=2), zorder=8)
    ax.annotate("MPC: goal, 14 s", (sx, sy), xytext=(5.0, sy - 1.3), fontsize=FS - 0.7,
                color=GREEN, arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=0.8, shrinkB=2), zorder=8)
ax.text(4.0, 0.22, "gain  +0.80 @ 2 Hz  (+0.38 vs DWA)  /  −0.10 @ 10 Hz", fontsize=FN - 0.4, color=INK, ha="center", fontweight="bold")

# (B') real renders: chase cam + depth view
ax = fig.add_subplot(gs[1, 1]); ev_frame(ax, "Isaac Sim, forward depth camera")
for k, (fn, x0, lab, bright) in enumerate((("funnel_closeup.png", 0.15, "chase view", 1.4),
                                           ("robot_depth_view.png", 4.1, "robot's 87° depth view", 1.0))):
    p = os.path.join(SRC, fn)
    if os.path.exists(p):
        im = Image.open(p).convert("RGB"); w, h = im.size
        nw = int(h * 16 / 9) if w / h > 16 / 9 else w
        im = im.crop(((w - nw) // 2, 0, (w + nw) // 2, h)) if w / h > 16 / 9 else im
        im = ImageEnhance.Brightness(im).enhance(bright)
        im = ImageEnhance.Contrast(im).enhance(1.15)
        ax.imshow(im, extent=(x0, x0 + 3.75, 1.2, 3.3), aspect="auto", zorder=2)
    ax.text(x0 + 1.875, 0.95, lab, fontsize=FS - 0.6, ha="center", color=INK)
# arrow to the mover in the chase view, and "not in view" on the depth image
ax.annotate("mover", (0.15 + 3.75 * 0.60, 1.2 + 2.1 * 0.55), xytext=(0.15 + 3.75 * 0.78, 1.2 + 2.1 * 0.82),
            fontsize=FS - 0.6, color="white", fontweight="bold", ha="center", va="center", path_effects=STROKE,
            arrowprops=dict(arrowstyle="-|>", color="white", lw=1.0), zorder=9)
ax.text(4.1 + 3.75 * 0.5, 1.2 + 2.1 * 0.5, "mover\nnot in view", fontsize=FS - 0.6, color=RED,
        ha="center", va="center", fontweight="bold", zorder=9)
ax.text(4.0, 0.22, "gain  87°: 0.00  /  180°: +0.13 (+0.25 aware)", fontsize=FN, color=INK, ha="center", fontweight="bold")

# (C') Jetson HIL numbers
ax = fig.add_subplot(gs[1, 2]); ev_frame(ax, "Jetson Orin Nano, hardware-in-the-loop")
ax.text(5.8, 3.3, "task success (n = 300)", fontsize=FS - 0.6, ha="center", color=INK)
hil = [("K=1 @ 10 Hz  (14 ms)", 0.713, ORANGE), ("K=2 @ 5 Hz  (26 ms)", 0.833, GREEN), ("K=3 @ 3.3 Hz  (39 ms)", 0.803, GREEN)]
ax.text(4.0, 3.45, "fixed model set", fontsize=FS - 1.0, ha="center", color=GREY, style="italic")
for i, (lab, s, col) in enumerate(hil):
    y = 2.75 - i * 0.8
    ax.text(0.2, y, lab, fontsize=FS - 0.3, color=INK, va="center")
    ax.add_patch(Rectangle((4.3, y - 0.2), 3.0 * s, 0.4, fc=col, ec="none"))
    ax.text(4.3 + 3.0 * s + 0.1, y, f"{s:.2f}", fontsize=FS, va="center", color=INK)
ax.text(4.0, 0.22, "0.71 → 0.83,  paired +0.12 [+0.07, +0.17]", fontsize=FN, color=INK, ha="center", fontweight="bold")

fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".svg"); fig.savefig(OUT + ".png", dpi=220)
print("saved", OUT + ".pdf/.svg/.png")
