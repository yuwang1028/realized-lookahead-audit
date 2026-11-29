"""Join measured Jetson latency with the sim success curves: the Edge figure.

Two panels:
  (left)  deploy-selectively on edge — per-decision latency decode on vs off,
          per variant; the decode heads are a train-time-only cost that
          collapses at deployment.
  (right) compute allocation on real silicon — under a fixed per-decision
          time budget, achievable replan frequency f = 1000/latency for each
          ensemble size K; overlaid with the L3 success each (K,f) reaches,
          so the Q3 "diversity vs freshness" trade becomes a hardware curve.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
J = json.load(open(os.path.join(HERE, "..", "results", "jetson_15w.json")))
rows = J["configs"]


def get(variant, decode, K, field):
    for r in rows:
        if r["variant"] == variant and r["decode"] == decode and r["K"] == K:
            return r[field]
    return None


plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8.5, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})
fig, _axs = plt.subplots(2, 1, figsize=(5.4, 2.4))   # single-column, stacked

# ---- panel 1: decode on/off latency per variant (K=1) ----
variants = ["full", "state", "dr"]
on = [get(v, True, 1, "lat_p50_ms") for v in variants]
off = [get(v, False, 1, "lat_p50_ms") for v in variants]
x = np.arange(len(variants))
ax[0].bar(x - 0.19, on, 0.36, label="decode on (train-time heads kept)",
          color="#c0734c")
ax[0].bar(x + 0.19, off, 0.36, label="decode off (deployed)", color="#177e70")
for i, (a, b) in enumerate(zip(on, off)):
    ax[0].text(i - 0.19, a + 0.6, f"{a:.0f}", ha="center", fontsize=9)
    ax[0].text(i + 0.19, b + 0.6, f"{b:.0f}", ha="center", fontsize=9)
ax[0].set_xticks(x); ax[0].set_xticklabels([v.upper() for v in variants])
ax[0].set_ylabel("Latency (ms)"); ax[0].set_ylim(0, 32)
ax[0].set_title("Deploy selectively on edge (Orin Nano, 15 W)")
ax[0].legend(fontsize=6.5, loc="upper right", ncol=2, frameon=False)
ax[0].grid(axis="y", alpha=0.3)

# ---- panel 2: hardware-in-the-loop K x f (controller ON the Jetson) ----
# results/hil_b15.json: the K-member ensemble runs on the Orin Nano GPU and
# drives the L3 sim; each decision's measured wall-clock latency sets its
# hold = ceil(lat / 15 ms). n=300 identical episodes per cell. Paired
# bootstrap differences vs K=1 come from jetson/hil_analyze.py.
HIL = json.load(open(os.path.join(HERE, "..", "results", "hil_b15.json")))
cells = {c["K"]: c for c in HIL["cells"]}
Ks = sorted(cells)
xs = [cells[k]["effective_hz"] for k in Ks]
ys = [cells[k]["success"]["mean"] for k in Ks]
err = [[ys[i] - cells[k]["success"]["ci95"][0] for i, k in enumerate(Ks)],
       [cells[k]["success"]["ci95"][1] - ys[i] for i, k in enumerate(Ks)]]
ax[1].errorbar(xs, ys, yerr=err, fmt="o", color="#2b6cb0", ms=8, capsize=4,
               lw=1.4, zorder=5)
ax[1].plot(xs, ys, color="#2b6cb0", lw=1.2, alpha=0.5)
paired = {2: "Δ +0.12 [+0.07,+0.17]", 3: "Δ +0.09 [+0.04,+0.14]"}
offs = {1: (-118, 12), 2: (8, -24), 3: (8, -24)}
for i, k in enumerate(Ks):
    c = cells[k]
    txt = f"K={k}: {c['latency_ms']['p50']:.0f} ms, hold {c['hold_steps']['mean']:.0f}, coll {c['collision']['mean']:.2f}"
    if k in paired:
        txt += f"\n{paired[k]}"
    ax[1].annotate(txt, (xs[i], ys[i]), textcoords="offset points",
                   xytext=offs[k], fontsize=6.3)
ax[1].axhline(0.27, color="#c25327", ls="--", lw=1.0)
ax[1].text(6.6, 0.29, "reactive 0.27", color="#c25327", fontsize=6.5, va="bottom")
ax[1].set_xlabel("Effective replan frequency on Orin Nano (Hz), 15 ms/step budget")
ax[1].set_ylabel("L3 success (n=300)")
ax[1].set_title("Hardware-in-the-loop: diversity (K) vs freshness (f)")
ax[1].set_xscale("log"); ax[1].set_xticks([3.33, 5, 10])
ax[1].set_xticklabels(["3.3", "5", "10"])
ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[1].grid(alpha=0.3); ax[1].set_ylim(0.2, 1.0)

fig.tight_layout(pad=0.5, h_pad=1.0)
out = os.path.join(HERE, "..", "results", "jetson_edge")
fig.savefig(out + ".png", dpi=150); fig.savefig(out + ".pdf"); fig.savefig(out + ".svg")
print(f"saved {out}.png/.pdf/.svg")

# ---- console table for the paper ----
print("\nvariant decode  K   p50ms  p90ms  energy(mJ)  mem(MB)")
for v in variants:
    for d in (True, False):
        for k in Ks:
            print(f"{v:5s}   {int(d)}    {k}   "
                  f"{get(v,d,k,'lat_p50_ms'):5.1f}  {get(v,d,k,'lat_p90_ms'):5.1f}  "
                  f"{get(v,d,k,'energy_mj_per_decision'):7.1f}   "
                  f"{get(v,d,k,'peak_mem_mb'):4.0f}")
