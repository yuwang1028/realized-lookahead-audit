"""Figure 7 (evidence: the realization gap). (a) training seeds with
bitwise-identical losses span 0.30-0.68 closed-loop; offline accuracy does
not order them. (b) true-rollout branches at the learner's divergence
states: the expert's action is recoverable in 83%, the learner's in 39%,
and the intervention head fires at 17% of truly critical states.
Numbers from PAPER_EVIDENCE (Phase A, 686 branches; identical-loss seeds)."""
import numpy as np
import matplotlib.pyplot as plt
import figstyle as S
S.use()
fig = plt.figure(figsize=(3.35, 1.45))

ax = fig.add_axes([0.12, 0.26, 0.34, 0.56]); S.tidy(ax)
seeds = ["seed A", "seed B", "seed C"]; closed = [0.68, 0.52, 0.30]
ax.bar(range(3), closed, 0.6, color=S.PURPLE, edgecolor="white", lw=0.4, zorder=3)
for i, v in enumerate(closed):
    ax.text(i, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6)
ax.set_xticks(range(3)); ax.set_xticklabels(seeds, fontsize=6.0); ax.set_ylim(0, 0.85)
ax.set_ylabel("closed-loop success", fontsize=6.2, labelpad=1.5); ax.tick_params(length=2, pad=1.5, labelsize=6)
ax.text(1, 0.80, "training loss 0.188 for all three", ha="center", fontsize=5.4, color=S.MUTED, style="italic")
fig.text(0.02, 0.97, "(a)  Offline loss orders nothing", fontsize=7.2, fontweight="bold", color=S.INK, va="top")

ax = fig.add_axes([0.60, 0.26, 0.38, 0.56]); S.tidy(ax)
labs = ["expert's\naction", "learner's\naction", "intervene\nhead"]; vals = [0.83, 0.39, 0.17]
cols = [S.PRIMARY, S.PURPLE, S.PURPLE_L]
ax.bar(range(3), vals, 0.6, color=cols, edgecolor="white", lw=0.4, zorder=3)
for i, v in enumerate(vals):
    ax.text(i, v + 0.02, f"{int(v*100)}%", ha="center", va="bottom", fontsize=5.6)
ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=5.6, linespacing=0.95); ax.set_ylim(0, 1.0)
ax.set_ylabel("recoverable / fires", fontsize=6.0, labelpad=1.5)
ax.tick_params(length=2, pad=1.5, labelsize=6)
fig.text(0.53, 0.97, "(b)  Recoverability at selected divergence states", fontsize=7.2, fontweight="bold", color=S.INK, va="top")
S.save(fig, "fig7_learned")
