"""Paper figure: Jetson hardware-in-the-loop K x f (single panel).
The decode-on/off latency panel moved to the supplement; this keeps the
figure that carries the allocation claim. Reads results/hil_b15.json.
Writes paper/fig/jetson_edge.{pdf,svg,png}.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = os.path.dirname(__file__)
R = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "paper", "fig", "jetson_edge")

HIL = json.load(open(os.path.join(R, "hil_b15.json")))
cells = {c["K"]: c for c in HIL["cells"]}
Ks = sorted(cells)
xs = [cells[k]["effective_hz"] for k in Ks]
ys = [cells[k]["success"]["mean"] for k in Ks]
err = [[ys[i] - cells[k]["success"]["ci95"][0] for i, k in enumerate(Ks)],
       [cells[k]["success"]["ci95"][1] - ys[i] for i, k in enumerate(Ks)]]

plt.rcParams.update({"font.size": 7, "axes.labelsize": 7.2, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.titlesize": 7.6})
fig, ax = plt.subplots(figsize=(3.35, 1.55))
ax.errorbar(xs, ys, yerr=err, fmt="o", color="#2b6cb0", ms=6, capsize=3.5, lw=1.3, zorder=5)
ax.plot(xs, ys, color="#2b6cb0", lw=1.1, alpha=0.5)
paired = {2: "Δ +0.12 [+0.07,+0.17]", 3: "Δ +0.09 [+0.04,+0.14]"}
offs = {1: (10, -4), 2: (-10, -26), 3: (6, 8)}
for i, k in enumerate(Ks):
    c = cells[k]
    txt = f"K={k}: {c['latency_ms']['p50']:.0f} ms, hold {c['hold_steps']['mean']:.0f}, coll {c['collision']['mean']:.2f}"
    if k in paired:
        txt += f"\n{paired[k]}"
    ax.annotate(txt, (xs[i], ys[i]), textcoords="offset points", xytext=offs[k], fontsize=5.8)
ax.axhline(0.81, color="#c25327", ls="--", lw=1.0)
ax.text(3.4, 0.835, "analytic reactive on this layer, 0.81", color="#c25327", fontsize=5.8)
ax.set_xlabel("effective replan frequency on Orin Nano (Hz)")
ax.set_ylabel("L3 success")
ax.set_xscale("log"); ax.set_xticks([3.33, 5, 10]); ax.set_xticklabels(["3.3", "5", "10"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.grid(alpha=0.3); ax.set_ylim(0.55, 0.95)
fig.tight_layout(pad=0.3)
for ext in (".pdf", ".svg"):
    fig.savefig(OUT + ext)
fig.savefig(OUT + ".png", dpi=220)
print("saved", OUT + ".pdf/.svg/.png")
