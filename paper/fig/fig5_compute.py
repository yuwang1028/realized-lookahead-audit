"""Figure 5 (evidence: compute). (a) hardware-in-the-loop K x f on the Jetson
Orin Nano, with the analytic reactive instrument on the same layer as the
reference; (b) the data-matched control: one model on the union of two
histories at 10 Hz vs the two-member ensemble of the same data at 5 Hz.
Data: results/hil_b15.json, results/exp_b_ensemble.json."""
import json, os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker
import figstyle as S
S.use()
R = os.path.join(os.path.dirname(__file__), "..", "..", "results")
rng = np.random.default_rng(0)
fig = plt.figure(figsize=(3.35, 1.7))

# (a) HIL
ax = fig.add_axes([0.13, 0.22, 0.36, 0.60]); S.tidy(ax)
H = json.load(open(os.path.join(R, "hil_b15.json"))); cells = {c["K"]: c for c in H["cells"]}; Ks = sorted(cells)
xs = [cells[k]["effective_hz"] for k in Ks]; ys = [cells[k]["success"]["mean"] for k in Ks]
err = [[ys[i] - cells[k]["success"]["ci95"][0] for i, k in enumerate(Ks)], [cells[k]["success"]["ci95"][1] - ys[i] for i, k in enumerate(Ks)]]
ax.errorbar(xs, ys, yerr=err, fmt="o-", ms=4, lw=1.1, capsize=2, color=S.PRIMARY, zorder=5)
for i, k in enumerate(Ks):
    ax.annotate(f"K={k}", (xs[i], ys[i]), textcoords="offset points", xytext=(0, 8 if k == 2 else (-11 if k == 1 else 8)), fontsize=5.6, ha="center", color=S.INK)
ax.axhline(0.81, color=S.GOLD, lw=1.0, ls="--", zorder=2); ax.text(6.3, 0.818, "analytic reactive 0.81", fontsize=5.2, color=S.GOLD, ha="left", va="bottom")
ax.set_xscale("log"); ax.set_xticks([3.33, 5, 10]); ax.set_xticklabels(["3.3", "5", "10"], fontsize=6)
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_ylim(0.6, 0.92); ax.set_yticks([0.6, 0.7, 0.8, 0.9]); ax.tick_params(length=2, pad=1.5, labelsize=6)
ax.set_xlabel("effective rate on Orin Nano (Hz)", fontsize=6.2, labelpad=1.5); ax.set_ylabel("L3 success", fontsize=6.4, labelpad=1.5)
fig.text(0.02, 0.97, "(a)  Fixed model set, on hardware", fontsize=7.2, fontweight="bold", color=S.INK, va="top")

# (b) data-matched
ax = fig.add_axes([0.60, 0.22, 0.38, 0.60]); S.tidy(ax)
B = json.load(open(os.path.join(R, "exp_b_ensemble.json")))
pairs = ["AB", "AC", "BC"]; x = np.arange(len(pairs)); w = 0.26
def ci(key):
    e = np.array(B[key]["episodes"]); bs = e[rng.integers(0, len(e), (10000, len(e)))].mean(1); return e.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
series = [("K2_{p}@5Hz", "ensemble of two, 5 Hz", S.PURPLE), ("U{p}_eqsteps@10Hz", "union model, 10 Hz (equal steps)", S.PRIMARY),
          ("U{p}_eqepoch@10Hz", "union model, 10 Hz (equal epochs)", S.PRIMARY_L)]
for k, (fmt, lab, col) in enumerate(series):
    vals = [ci(fmt.format(p=p)) for p in pairs]
    ax.bar(x + (k - 1) * w, [v[0] for v in vals], w, yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]],
           color=col, edgecolor="white", lw=0.4, capsize=1.5, error_kw=dict(lw=0.7), label=lab, zorder=3)
ax.set_xticks(x); ax.set_xticklabels([f"{p[0]}+{p[1]}" for p in pairs], fontsize=6.2); ax.set_xlabel("merged collection histories", fontsize=6.2, labelpad=1.5)
ax.set_ylim(0.3, 1.2); ax.set_ylabel("L3 success", fontsize=6.4, labelpad=1.5); ax.tick_params(length=2, pad=1.5, labelsize=6)
ax.legend(fontsize=4.8, frameon=False, loc="upper center", handlelength=1.0, labelspacing=0.25)
fig.text(0.53, 0.97, "(b)  Same data, same compute", fontsize=7.2, fontweight="bold", color=S.INK, va="top")
S.save(fig, "fig5_compute")
