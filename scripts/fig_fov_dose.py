"""Paper figure: FOV dose-response from the n=60 rerun
(results/isaac_q1_op3_fov2_<fov>_<plain|aware>.json), with paired
bootstrap CIs over identical seeds. Writes paper/fig/fov_dose.{pdf,svg,png}.
Usage: python scripts/fig_fov_dose.py
"""
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
R = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "paper", "fig", "fov_dose")
rng = np.random.default_rng(0)
GREEN, ORANGE, INK, GREY = "#177e70", "#d9822b", "#333333", "#8a94a6"

cells = {}
for p in glob.glob(os.path.join(R, "isaac_q1_op3_fov2_*.json")):
    fov, cond = os.path.basename(p).replace("isaac_q1_op3_fov2_", "").replace(".json", "").split("_", 1)
    cells[(int(fov), cond)] = json.load(open(p))
fovs = sorted({f for f, c in cells if c == "plain"})


def gain_ci(d):
    x = np.array(d["mpc"]["episodes"]) - np.array(d["reactive"]["episodes"])
    bs = x[rng.integers(0, len(x), (20000, len(x)))].mean(1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


plt.rcParams.update({"font.size": 6.6, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "axes.titlesize": 7})
fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.55), width_ratios=[1.25, 1.0])
ax = axes[0]
for cond, col, lab in (("plain", ORANGE, "plain MPC"), ("aware", GREEN, "visibility-aware")):
    g = np.array([gain_ci(cells[(f, cond)]) for f in fovs])
    ax.errorbar(fovs, g[:, 0], yerr=[g[:, 0] - g[:, 1], g[:, 2] - g[:, 0]], fmt="o-", ms=2.8,
                lw=1.2, capsize=1.8, color=col, label=lab)
ax.axhline(0, color=GREY, lw=0.8, ls="--")
ax.set_xlabel("field of view (deg)")
ax.set_ylabel("gain (MPC − reactive)")
ax.set_xticks(fovs); ax.set_xticklabels([str(f) for f in fovs], rotation=45)
ax.legend(fontsize=5.8, frameon=False, loc="upper left")
ax.grid(alpha=0.3); ax.set_title("(a) dose–response, 60 eps/cell")

# (b) 2x2 at equal sensing policy
D = {}
for f in (87, 120, 180):
    for cond in ("nolook", "look"):
        p = os.path.join(R, f"isaac_q1_op3_D_{f}_{cond}.json")
        if os.path.exists(p):
            D[(f, cond)] = json.load(open(p))
ax = axes[1]
x = np.arange(3); w = 0.2
if D:
    for i, (ctrl, cond, col, hatch, lab) in enumerate((
            ("reactive", "nolook", ORANGE, "", "VFH"),
            ("reactive", "look", ORANGE, "//", "VFH + look"),
            ("mpc", "nolook", GREEN, "", "MPC"),
            ("mpc", "look", GREEN, "//", "MPC + look"))):
        vals = [D[(f, cond)][ctrl]["success"] for f in (87, 120, 180)]
        ax.bar(x + (i - 1.5) * w, vals, w, color=col, hatch=hatch, edgecolor="white", lw=0.4, label=lab)
ax.set_xticks(x); ax.set_xticklabels(["87°", "120°", "180°"])
ax.set_ylabel("success"); ax.set_ylim(0, 0.62)
ax.legend(fontsize=5.4, frameon=False, ncol=2, loc="upper left", handlelength=1.1, columnspacing=0.8)
ax.grid(axis="y", alpha=0.3); ax.set_title("(b) equal sensing policy")
fig.tight_layout(pad=0.25, w_pad=0.8)
for ext in (".pdf", ".svg"):
    fig.savefig(OUT + ext)
fig.savefig(OUT + ".png", dpi=220)
print("saved", OUT + ".pdf/.svg/.png")
for f in fovs:
    for cond in ("plain", "aware"):
        m, lo, hi = gain_ci(cells[(f, cond)])
        print(f"  {f:>3}  {cond:6s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
