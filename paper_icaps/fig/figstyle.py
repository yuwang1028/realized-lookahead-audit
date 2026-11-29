"""Shared visual grammar for every figure in the paper, distilled from the
top-conference Figure-1 gallery (qwdwqfwq/topconf-paper-figure-gallery,
FigureForge design contract): 3-5 substantial panels on a white canvas, each a
rounded container with a light tint, a coarse outer border and a bold header;
fine-bordered modules inside (solid = concrete, dashed = optional/conceptual);
left-to-right reading with block arrows between panels; every module region
filled with a real diagram, mini chart or label; one primary hue, one accent,
neutral greys, pastel panel tints; four type levels (title / panel header /
label / note)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

# ---- palette (exact values used everywhere) ----
INK = "#1f2328"; MUTED = "#6a6f76"; LINE = "#9aa0a6"; GRID = "#e3e5e8"
PRIMARY = "#2f6db5"; PRIMARY_L = "#a9c4e6"      # blue: receiver / belief / ours-neutral
ACCENT = "#d9532b"; ACCENT_L = "#f3b9a6"         # orange-red: hazard / sender-side
GREEN = "#2e9e6a"; GREEN_L = "#b7e0c8"           # green: UAV / improvement
PURPLE = "#7b5cc4"; PURPLE_L = "#d2c6ee"         # purple: learned
OURS = "#c43d7a"; OURS_L = "#f0bfd6"             # magenta: decision-relevant
GOLD = "#d9a21b"; GOLD_L = "#f4e1a6"
BLACK = "#1f2328"
TINT = {"blue": "#eef3fa", "green": "#eef7f1", "rose": "#fbf0f3", "cream": "#faf6ec", "grey": "#f3f4f6"}
SERIES = {"none": "#8c939b", "unc": PRIMARY, "event": "#5e8fc9", "w2c": "#7fa7d6", "impact": "#e8972b",
          "learned": PURPLE, "dr": OURS, "full": BLACK, "oracle": "#444a52"}

def use():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2, "axes.edgecolor": LINE, "axes.linewidth": 0.8, "xtick.color": INK, "ytick.color": INK,
        "axes.labelcolor": INK, "text.color": INK, "axes.grid": False, "savefig.facecolor": "white",
        "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "ps.fonttype": 42})

# ---- figure-space containers (coordinates in figure fraction) ----
def panel(fig, x, y, w, h, title, tint="blue", tag=None, lw=1.6, radius=0.012, header_size=9.2):
    """Rounded panel with tint fill, coarse border and a bold header. Returns the header baseline y."""
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", transform=fig.transFigure,
                                  facecolor=TINT[tint], edgecolor=INK, lw=lw, zorder=-2, mutation_aspect=fig.get_figwidth() / fig.get_figheight()))
    t = (f"{tag}  " if tag else "") + title
    fig.text(x + 0.012, y + h - 0.012, t, fontsize=header_size, fontweight="bold", color=INK, va="top", ha="left", zorder=5)
    return y + h - 0.012

def block_arrow(fig, x0, x1, y, color=INK, width=0.05):
    """Thick block arrow between panels, in figure coordinates."""
    hw = width / 2; head = (x1 - x0) * 0.45; shaft = hw * 0.5
    pts = [(x0, y - shaft), (x1 - head, y - shaft), (x1 - head, y - hw), (x1, y), (x1 - head, y + hw), (x1 - head, y + shaft), (x0, y + shaft)]
    fig.add_artist(Polygon(pts, closed=True, transform=fig.transFigure, facecolor=color, edgecolor="none", zorder=6))

def chip(fig, x, y, label, value, color=PRIMARY, w=0.28, h=0.075, value_size=9.5, label_size=6.6):
    """Metric chip: small label above a bold number, on a white rounded card."""
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.006", transform=fig.transFigure,
                                  facecolor="white", edgecolor=LINE, lw=0.6, zorder=3, mutation_aspect=fig.get_figwidth() / fig.get_figheight()))
    fig.text(x + 0.008, y + h - 0.012, label, fontsize=label_size, color=MUTED, va="top", ha="left", zorder=4)
    fig.text(x + 0.008, y + 0.012, value, fontsize=value_size, fontweight="bold", color=color, va="bottom", ha="left", zorder=4)

# ---- axes-space modules ----
def module(ax, x, y, w, h, text="", fill="white", edge=INK, dashed=False, lw=0.9, fontsize=7, textcolor=INK, radius=0.25, zorder=3, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", facecolor=fill, edgecolor=edge, lw=lw,
                                linestyle=(0, (3, 2)) if dashed else "-", zorder=zorder))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color=textcolor, zorder=zorder + 1,
                fontweight="bold" if bold else "normal", linespacing=1.15)

def arrow(ax, p, q, color=INK, lw=1.0, dashed=False, style="-|>", ms=8, zorder=4, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, linestyle=(0, (3, 2)) if dashed else "-",
                                 connectionstyle=f"arc3,rad={rad}", zorder=zorder))

def blank(ax, xlim=(0, 10), ylim=(0, 10)):
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off"); ax.patch.set_alpha(0); ax.set_zorder(2)

ARROW = r"$\rightarrow$"

def tidy(ax, grid_axis="y"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(LINE); ax.spines["bottom"].set_color(LINE)
    if grid_axis: ax.grid(axis=grid_axis, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True); ax.patch.set_alpha(0); ax.set_zorder(2)

def save(fig, stem, dpi=240):
    import os
    out = os.path.dirname(os.path.abspath(__file__))
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(out, f"{stem}.{ext}"), dpi=dpi, bbox_inches="tight", facecolor="white", pad_inches=0.02)
    print("wrote", stem)
