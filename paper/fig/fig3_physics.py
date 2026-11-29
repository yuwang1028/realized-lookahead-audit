"""Figure 3 (evidence: physics). (a) two-axis gain heatmap on the 2D testbed;
(b) Isaac reactive-baseline audit at the two commitment operating points.
Data: results/q1v2_two_axis.json, results/isaac_q1_op{1,4}_A_*.json."""
import json, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import figstyle as S
S.use()
R = os.path.join(os.path.dirname(__file__), "..", "..", "results")

fig = plt.figure(figsize=(3.35, 2.65))
# (a) heatmap
ax = fig.add_axes([0.14, 0.62, 0.60, 0.29])
rows = json.load(open(os.path.join(R, "q1v2_two_axis.json")))
dcs = sorted({r["d_commit"] for r in rows}); ascs = sorted({r["agent_scale"] for r in rows})
M = np.full((len(ascs), len(dcs)), np.nan)
for r in rows:
    M[ascs.index(r["agent_scale"]), dcs.index(r["d_commit"])] = r["gain"]
cmap = LinearSegmentedColormap.from_list("g", ["#ffffff", S.PRIMARY_L, S.PRIMARY])
im = ax.imshow(M, origin="lower", cmap=cmap, vmin=0, vmax=0.45, aspect="auto")
for i in range(len(ascs)):
    for j in range(len(dcs)):
        ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=6.0, color="white" if M[i, j] > 0.28 else S.INK)
ax.set_xticks(range(len(dcs))); ax.set_xticklabels([f"{d:.2f}" for d in dcs], fontsize=6.2)
ax.set_yticks(range(len(ascs))); ax.set_yticklabels([f"{a:.1f}×" for a in ascs], fontsize=6.2)
ax.set_xlabel("commitment distance $d_{\\mathrm{commit}}$ (m)", fontsize=6.6, labelpad=1.5)
ax.set_ylabel("hazard / robot speed", fontsize=6.6, labelpad=1.5)
for s in ax.spines.values(): s.set_color(S.LINE)
ax.tick_params(length=2, pad=1.5)
cax = fig.add_axes([0.76, 0.62, 0.02, 0.29]); cb = fig.colorbar(im, cax=cax); cb.ax.tick_params(labelsize=5.8, length=2)
cb.set_label("gain (MPC − reactive)", fontsize=6.0, labelpad=2)
fig.text(0.02, 0.965, "(a)  Two deficits open the niche", fontsize=7.4, fontweight="bold", color=S.INK, va="top")

# (b) Isaac audit
ax = fig.add_axes([0.14, 0.09, 0.84, 0.27]); S.tidy(ax)
variants = [("mpc", "MPC", S.PRIMARY), ("hold", "VFH hold-aware", S.GOLD), ("naive", "VFH hold-blind", "#e2c15c"),
            ("dwa", "DWA", S.MUTED), ("vo", "velocity obstacles", S.GREEN)]
ops = [(1, "OP2: 10 Hz"), (4, "OP4: 2 Hz")]
x = np.arange(len(ops)); w = 0.15
for k, (tag, lab, col) in enumerate(variants):
    vals = []
    for opi, _ in ops:
        d = json.load(open(os.path.join(R, f"isaac_q1_op{opi}_A_{'hold' if tag == 'mpc' else tag}.json")))
        vals.append(d["mpc"]["success"] if tag == "mpc" else d["reactive"]["success"])
    ax.bar(x + (k - 2) * w, vals, w, color=col, edgecolor="white", lw=0.4, label=lab, zorder=3)
    for xi, v in zip(x + (k - 2) * w, vals):
        ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.0, color=S.INK)
ax.set_xticks(x); ax.set_xticklabels([o[1] + ", same physics" for o in ops], fontsize=6.4)
ax.set_ylim(0, 1.3); ax.set_yticks([0, 0.5, 1.0]); ax.set_ylabel("success", fontsize=6.6, labelpad=1.5)
ax.tick_params(length=2, pad=1.5)
ax.legend(ncol=5, fontsize=4.9, frameon=False, loc="upper left", bbox_to_anchor=(-0.02, 1.02), handlelength=0.9, columnspacing=0.7, handletextpad=0.4)
fig.text(0.02, 0.445, "(b)  Isaac audit: the 2 Hz gain survives stronger baselines", fontsize=7.4, fontweight="bold", color=S.INK, va="top")
S.save(fig, "fig3_physics")
