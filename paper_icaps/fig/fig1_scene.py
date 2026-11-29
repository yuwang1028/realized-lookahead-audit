"""Figure 1 (2026-11-25, advisor layout v3): real Isaac scene context (left, three stacked renders with
minimal callouts) + a two-layer result panel (right): slope chart with per-cell Clopper-Pearson
intervals and the paired-gain box, then a bar table of the gain over each reference planner.
Renders come from the supplement's Figure 1 set (fig/isaac_renders/, copied from paper/fig/isaac_renders/);
they are cropped only; callouts name objects that are in the frame, no trajectories are drawn.
Panel (d) data are the Table 1 audit rows (ledger): MPC 0.70/0.85, hold-aware VFH 0.75/0.08 (100 paired
episodes per cell; CP95 intervals computed from k/100), paired gains -0.05 [-0.18,+0.08] and +0.77 [+0.68,+0.85];
gains vs DWA +0.06/+0.38 and VO +0.15/+0.44."""
import os
from math import comb
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import Rectangle
import figstyle as S
S.use()
INK, MUTED, GRID = S.INK, S.MUTED, S.GRID
BLUE, ORANGE = S.PRIMARY, S.ACCENT
HERE = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(HERE, "isaac_renders")

# ---------- data (Table 1 audit rows) ----------
N = 100
MPC = {"OP2": 0.70, "OP4": 0.85}; VFH = {"OP2": 0.75, "OP4": 0.08}
GAIN = {"OP2": (-0.05, -0.18, 0.08), "OP4": (0.77, 0.68, 0.85)}
REF = [("Hold-aware VFH", -0.05, 0.77), ("DWA", 0.06, 0.38), ("VO", 0.15, 0.44)]

def cp95(k, n):
    """Exact Clopper-Pearson 95% interval for k successes of n (same rule as the paper's rate intervals)."""
    cdf = lambda kk, p: sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(kk + 1))
    def bis(f):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if f(m) else (lo, m)
        return lo
    lo = 0.0 if k == 0 else bis(lambda p: 1 - cdf(k - 1, p) <= 0.025)
    hi = 1.0 if k == n else bis(lambda p: cdf(k, p) > 0.025)
    return lo, hi
CI = {(nm, op): cp95(int(round(v * N)), N) for nm, d in (("MPC", MPC), ("VFH", VFH)) for op, v in d.items()}
print("CP95:", {k: (round(a, 3), round(b, 3)) for k, (a, b) in CI.items()})

# ---------- renders: crops (y0:y1, x0:x1) ----------
def crop(path, y0, y1, x0, x1): return mpimg.imread(path)[y0:y1, x0:x1]
TOP = crop(os.path.join(RD, "top_funnel.png"), 242, 678, 80, 1520)          # 1440 x 460
FUN = crop(os.path.join(RD, "funnel_closeup.png"), 318, 694, 180, 1420)     # 1240 x 404
DEP = crop(os.path.join(RD, "robot_depth_view.png"), 120, 314, 0, 640)       # 640 x 208

FW, FH = 7.0, 2.55
fig = plt.figure(figsize=(FW, FH))
LBOX = dict(boxstyle="round,pad=0.25,rounding_size=0.2", fc="white", ec="none", alpha=0.92)

def scene(y, h, im, title):
    ax = fig.add_axes([0.012, y, 0.365, h])
    kw = {"cmap": "gray", "vmin": 0, "vmax": 1} if im.ndim == 2 else {}
    ax.imshow(im, aspect="auto", interpolation="bilinear", **kw)
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_edgecolor("#c8ccd0"); s_.set_linewidth(0.6)
    ax.text(0.015, 0.95, title, transform=ax.transAxes, fontsize=6.2, fontweight="bold", color=INK, ha="left", va="top", bbox=LBOX, zorder=5)
    return ax
def callout(ax, xy, xytext, text, dark_bg=True):
    ax.annotate(text, xy=xy, xytext=xytext, fontsize=5.5, color=INK, ha="center", va="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.2", fc="white", ec="#9aa0a6", lw=0.4),
                arrowprops=dict(arrowstyle="-|>", color="white" if dark_bg else INK, lw=0.7, mutation_scale=6, shrinkA=0, shrinkB=2))

# ---- left column ----
top, bottom, gap = 0.975, 0.03, 0.022
h = (top - bottom - 2 * gap) / 3
a = scene(top - h, h, TOP, "(a) Corridor (top view)")
callout(a, (548, 192), (760, 70), "Carter")
callout(a, (338, 214), (190, 330), "mover")
callout(a, (556, 242), (720, 340), "mover")
b = scene(top - 2 * h - gap, h, FUN, "(b) Funnel (close-up)")
callout(b, (640, 272), (420, 130), "Carter")
callout(b, (782, 150), (1010, 80), "mover")
callout(b, (700, 322), (1010, 330), "1–2 m gap")
c = scene(top - 3 * h - 2 * gap, h, DEP, "(c) Depth view (87°)")
callout(c, (500, 128), (175, 150), "mover not in view\n(this instant)", dark_bg=False)

# ---- right half ----
RX = 0.445
fig.text(RX, 0.955, "(d)  Same physics, different realized planning value", fontsize=7.6, fontweight="bold", color=INK, ha="left", va="center")
fig.text(RX, 0.90, "Isaac Sim, unchanged dynamics; 100 paired episodes per cell; error bars: 95% Clopper–Pearson",
         fontsize=5.6, color=MUTED, ha="left", va="center")

# top layer: slope chart
axA = fig.add_axes([0.505, 0.455, 0.265, 0.39])
for s_ in ("top", "right"): axA.spines[s_].set_visible(False)
for s_ in ("left", "bottom"): axA.spines[s_].set_linewidth(0.6)
axA.tick_params(length=2.5, width=0.6, pad=2)
x = [0, 1]
for nm, d, col, fmt, lab, dx in (("MPC", MPC, BLUE, "-o", "analytic MPC (lookahead)", 0.035), ("VFH", VFH, ORANGE, "--s", "hold-aware reactive (VFH)", -0.035)):
    ys = [d["OP2"], d["OP4"]]; err = np.array([[d[op] - CI[(nm, op)][0] for op in ("OP2", "OP4")], [CI[(nm, op)][1] - d[op] for op in ("OP2", "OP4")]])
    axA.errorbar([xx + dx for xx in x], ys, yerr=err, fmt=fmt, color=col, lw=1.5, ms=3.9, capsize=2.0, capthick=0.7, elinewidth=0.7, zorder=4, label=lab)
axA.text(-0.09, MPC["OP2"] - 0.02, f"{MPC['OP2']:.2f}", color=BLUE, fontsize=6.6, ha="right", va="top", fontweight="bold")
axA.text(-0.09, VFH["OP2"] + 0.02, f"{VFH['OP2']:.2f}", color=ORANGE, fontsize=6.6, ha="right", va="bottom", fontweight="bold")
axA.text(1.09, MPC["OP4"], f"{MPC['OP4']:.2f}", color=BLUE, fontsize=6.6, ha="left", va="center", fontweight="bold")
axA.text(1.09, VFH["OP4"], f"{VFH['OP4']:.2f}", color=ORANGE, fontsize=6.6, ha="left", va="center", fontweight="bold")
axA.legend(loc="lower left", frameon=False, fontsize=5.7, handlelength=1.8, borderaxespad=0.2, labelspacing=0.3)
axA.set_xlim(-0.45, 1.45); axA.set_ylim(0, 1.05); axA.set_xticks(x)
axA.set_xticklabels(["$\\bf{0.1\\ s\\ hold}$\n(OP2 · 10 Hz replanning)", "$\\bf{0.5\\ s\\ hold}$\n(OP4 · 2 Hz replanning)"], fontsize=6.0)
axA.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); axA.set_ylabel("closed-loop success", fontsize=6.4); axA.tick_params(axis="y", labelsize=5.9)
axA.yaxis.grid(True, color=GRID, lw=0.5); axA.set_axisbelow(True)

# paired-gain box (right of the chart)
bx, by, bw, bh = 0.805, 0.50, 0.185, 0.345
fig.patches.append(Rectangle((bx, by), bw, bh, transform=fig.transFigure, fc="#f7f8fa", ec="#c8ccd0", lw=0.6, zorder=1))
fig.text(bx + 0.012, by + bh - 0.035, "Paired gain of MPC over\nhold-aware VFH\n(paired bootstrap 95%)", fontsize=6.0, fontweight="bold", color=INK, ha="left", va="top", linespacing=1.2)
for op, yy in (("OP2", by + 0.118), ("OP4", by + 0.028)):
    g, lo, hi = GAIN[op]; col = INK if g < 0 else BLUE
    fig.text(bx + 0.012, yy + 0.028, f"{op}:", fontsize=6.4, color=INK, ha="left", va="center")
    fig.text(bx + 0.062, yy + 0.028, f"{g:+.2f}".replace("-", "−"), fontsize=8.6, fontweight="bold", color=col, ha="left", va="center")
    fig.text(bx + 0.062, yy - 0.018, f"[{lo:+.2f}, {hi:+.2f}]".replace("-", "−"), fontsize=5.8, color=MUTED, ha="left", va="center")

# bottom layer: gain over reference planners (bar table, two columns)
sy, sh = 0.075, 0.26
fig.text(RX, sy + sh - 0.03, "Gain over\nreference\nplanners", fontsize=6.4, fontweight="bold", color=INK, ha="left", va="top", linespacing=1.2)
fig.text(RX, sy - 0.012, "paired MPC gain,\nTable 1", fontsize=5.3, color=MUTED, ha="left", va="bottom", linespacing=1.2)
rows_y = [sy + sh - 0.075 - i * 0.065 for i in range(3)]
fig.text(0.575, sy + sh - 0.03, "Gain at $\\bf{OP2}$ (0.1 s)", fontsize=5.6, color=INK, ha="left", va="center")
fig.text(0.785, sy + sh - 0.03, "Gain at $\\bf{OP4}$ (0.5 s)", fontsize=5.6, color=INK, ha="left", va="center")
fig.add_artist(plt.Line2D([0.575, 0.99], [sy + sh - 0.052] * 2, transform=fig.transFigure, color="#c8ccd0", lw=0.5))
scale = 0.18  # figure-fraction width per +1.00 gain
for i, (name, g2, g4) in enumerate(REF):
    yy = rows_y[i]
    fig.text(0.575, yy, name, fontsize=5.8, color=INK, ha="left", va="center")
    for g, x0, shade in ((g2, 0.678, 0.55), (g4, 0.80, 1.0)):
        w = abs(g) * scale; col = ORANGE if g < 0 else BLUE
        fig.patches.append(Rectangle((x0 if g >= 0 else x0 - w, yy - 0.016), w, 0.032, transform=fig.transFigure, fc=col, ec="none", alpha=0.45 + 0.55 * shade, zorder=2))
        fig.text((x0 + w + 0.006) if g >= 0 else (x0 + 0.006), yy, f"{g:+.2f}".replace("-", "−"), fontsize=5.7, color=INK, ha="left", va="center", fontweight="bold" if shade == 1.0 else "normal")
    for xv in (0.678, 0.80):
        fig.add_artist(plt.Line2D([xv, xv], [yy - 0.022, yy + 0.022], transform=fig.transFigure, color="#9aa0a6", lw=0.4))

for ext in ("pdf", "svg", "png"):
    fig.savefig(os.path.join(HERE, f"fig1_scene.{ext}"), dpi=300)
print("wrote fig1_scene.pdf/svg/png")
