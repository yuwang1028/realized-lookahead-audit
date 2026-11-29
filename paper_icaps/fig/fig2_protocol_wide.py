"""Figure 2 (experimental protocol, full-width horizontal, 2026-11-24).
Main flow left-to-right: environment -> shared contract -> paired planners -> evaluation outputs -> offline audit (Alg. 1, right column).
Bottom row: the controlled variations behind RQ1 / RQ2 / RQ3, each pointing at the stage it perturbs.
Content mirrors sec/3_framework.tex (task, contract, instruments, pairing, Eq. 1) and the RQ sections; nothing new."""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import figstyle as S
S.use()
INK, MUTED, LINE = S.INK, S.MUTED, S.LINE
BLUE, ORANGE, GREEN, PURPLE = S.PRIMARY, S.ACCENT, S.GREEN, S.PURPLE
HERE = os.path.dirname(os.path.abspath(__file__))

W, H = 100.0, 31.6
fig = plt.figure(figsize=(7.0, 2.08)); ax = fig.add_axes([0, 0, 1, 1]); S.blank(ax, (0, W), (0, H))

def box(x, y, w, h, title, body, fill, edge, tfs=7.2, bfs=6.0, num=None, lw=0.9, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fill, ec=edge, lw=lw, zorder=3, ls="--" if dashed else "-"))
    if title:
        head = (f"{num} · " if num else "") + title
        ax.text(x + 1.3, y + h - 1.2, head, fontsize=tfs, fontweight="bold", color=INK, ha="left", va="top", zorder=4)
    if body: ax.text(x + 1.3, y + 1.1, body, fontsize=bfs, color=INK, ha="left", va="bottom", zorder=4, linespacing=1.18)

# ---- layout: rows occupy x in [2, 82]; the audit column sits at the right ----
XL, XR = 2.0, 82.0
# ---- main flow (top row) ----
y0, h0, gap = 18.2, 12.4, 2.4
w0 = (XR - XL - 3 * gap) / 4
xs = [XL + i * (w0 + gap) for i in range(4)]
main = [
    ("Environment", "20 m layouts: corridor,\nblind corner, warehouse;\nmoving hazards;\nPhysX (Isaac) and 2D", S.TINT["grey"], LINE),
    ("Shared contract", "lidar $\\rightarrow$ occupancy grid +\ntracked hazards (CV tracker);\ndepth view: FOV check only;\none contract for all planners", S.TINT["blue"], BLUE),
    ("Paired planners", "hold-aware VFH, DWA, VO,\nanalytic MPC; learned\npredictors via the MPC's\nbank and selector", S.TINT["blue"], BLUE),
]
for i, (t, b, f, e) in enumerate(main):
    box(xs[i], y0, w0, h0, t, b, f, e, num=i + 1)
    S.arrow(ax, (xs[i] + w0 + 0.3, y0 + h0 / 2), (xs[i + 1] - 0.3, y0 + h0 / 2), lw=1.3, ms=10)
# stage 4: two evaluation outputs
x4 = xs[3]; box(x4, y0, w0, h0, "Evaluation outputs", "", S.TINT["green"], GREEN, num=4)
sub_h = 4.2
sy2 = y0 + 0.7; sy1 = sy2 + sub_h + 0.5
ax.add_patch(FancyBboxPatch((x4 + 0.9, sy1), w0 - 1.8, sub_h, boxstyle="round,pad=0,rounding_size=0.5", fc="white", ec=GREEN, lw=0.6, zorder=4))
ax.text(x4 + 1.6, sy1 + sub_h / 2, "closed-loop value:\npaired success, collisions,\nconfidence intervals", fontsize=5.5, color=INK, ha="left", va="center", zorder=5, linespacing=1.08)
ax.add_patch(FancyBboxPatch((x4 + 0.9, sy2), w0 - 1.8, sub_h, boxstyle="round,pad=0,rounding_size=0.5", fc="white", ec=PURPLE, lw=0.6, zorder=4))
ax.text(x4 + 1.6, sy2 + sub_h / 2, "counterfactual validity:\nbranches, regret,\nranking agreement", fontsize=5.5, color=INK, ha="left", va="center", zorder=5, linespacing=1.08)

# ---- controlled variations (bottom row) ----
y1, h1, gap1 = 3.0, 10.6, 2.4
w1 = (XR - XL - 2 * gap1) / 3
xr = [XL + i * (w1 + gap1) for i in range(3)]
ax.text(XL, y1 + h1 + 1.6, "controlled experimental variations", fontsize=6.4, color=MUTED, style="italic", ha="left", va="center")
rqs = [
    ("RQ1 · Physical execution", "commitment / replan interval\n(0.1 vs 0.5 s); hazard speed;\nreference planner (four families)", S.TINT["cream"], S.GOLD),
    ("RQ2 · Sensing & compute", "field of view, observation recency;\nbudget $C \\approx K \\cdot f$: ensemble size\nvs replan rate (Jetson-measured\nlatency); label horizon", S.TINT["rose"], ORANGE),
    ("RQ3 · Decision & evaluation", "interface: scalar risk vs hazard\nstate + geometry; counterfactual\nhold (2 s vs native); bank (7 vs 11)", S.TINT["blue"], PURPLE),
]
for i, (t, b, f, e) in enumerate(rqs):
    box(xr[i], y1, w1, h1, t, b, f, e, tfs=7.0, bfs=5.9)
for xa, j in [(xr[0] + 23, 0), (xr[1] + 11, 1), (xr[1] + 19, 2), (xr[2] + 18, 3)]:
    S.arrow(ax, (xa, y1 + h1 + 0.2), (xs[j] + w0 / 2 + (xa - xs[j] - w0 / 2) * 0.3, y0 - 0.3), color=MUTED, lw=0.7, dashed=True, ms=6, zorder=2)

# ---- offline audit column (Algorithm 1): where the evidence goes, not a control loop ----
xa0, wa = 86.0, 12.0
ya0, ha = y1, y0 + h0 - y1
box(xa0, ya0, wa, ha, "", "", "white", INK, dashed=True, lw=0.8)
ax.text(xa0 + wa / 2, ya0 + ha - 1.2, "Offline audit", fontsize=7.0, fontweight="bold", color=INK, ha="center", va="top", zorder=4)
ax.text(xa0 + wa / 2, ya0 + ha - 4.4, "(Algorithm 1)", fontsize=6.0, color=INK, ha="center", va="top", zorder=4)
gates = [("G1", "physical\nopportunity", S.GOLD), ("G2", "decision\nrealization", PURPLE), ("G3", "evaluation\nvalidity", GREEN)]
gh, ggap = 4.4, 0.9
gy_top = ya0 + ha - 7.4
for k, (g, lab, col) in enumerate(gates):
    gy = gy_top - gh - k * (gh + ggap)
    ax.add_patch(FancyBboxPatch((xa0 + 0.9, gy), wa - 1.8, gh, boxstyle="round,pad=0,rounding_size=0.5", fc="white", ec=col, lw=0.8, zorder=4))
    ax.text(xa0 + 1.6, gy + gh / 2, g, fontsize=6.6, fontweight="bold", color=col, ha="left", va="center", zorder=5)
    ax.text(xa0 + 4.6, gy + gh / 2, lab, fontsize=5.5, color=INK, ha="left", va="center", zorder=5, linespacing=1.05)
ax.text(xa0 + wa / 2, ya0 + 1.0, "evidence-driven;\nnot a control loop", fontsize=5.4, color=MUTED, style="italic", ha="center", va="bottom", zorder=4, linespacing=1.1)
S.arrow(ax, (x4 + w0 + 0.3, y0 + h0 / 2), (xa0 - 0.3, y0 + h0 / 2), lw=1.1, ms=9)
ax.text(W - 1.0, 0.6, "closed-loop contrasts use paired seeds; counterfactual statistics use episode-cluster bootstrap intervals", fontsize=5.9, color=MUTED, ha="right", va="bottom", style="italic")
for ext in ("pdf", "svg", "png"):
    fig.savefig(os.path.join(HERE, f"fig2_protocol_wide.{ext}"), dpi=300)
print("wrote fig2_protocol_wide.pdf/svg/png")
