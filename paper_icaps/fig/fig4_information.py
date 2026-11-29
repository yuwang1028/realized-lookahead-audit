"""Figure 4 (evidence: information). (a) foresight gain vs field of view,
plain and visibility-aware MPC, paired intervals; (b) what field of view
changes: pre-commitment detection (flat at ~1), in-view fraction before the
decision, and MPC success when the critical hazard is still in view.
Data: results/isaac_q1_op3_fov2_<fov>_<plain|aware>.json (n=60)."""
import glob, json, os
import numpy as np
import matplotlib.pyplot as plt
import figstyle as S
S.use()
R = os.path.join(os.path.dirname(__file__), "..", "..", "results")
rng = np.random.default_rng(0)
cells = {}
for p in glob.glob(os.path.join(R, "isaac_q1_op3_fov2_*.json")):
    fov, cond = os.path.basename(p).replace("isaac_q1_op3_fov2_", "").replace(".json", "").split("_", 1)
    cells[(int(fov), cond)] = json.load(open(p))
fovs = sorted({f for f, c in cells if c == "plain"})


def gain_ci(d):
    x = np.array(d["mpc"]["episodes"]) - np.array(d["reactive"]["episodes"])
    bs = x[rng.integers(0, len(x), (20000, len(x)))].mean(1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


fig = plt.figure(figsize=(3.35, 1.8))
ax = fig.add_axes([0.13, 0.20, 0.38, 0.62]); S.tidy(ax)
for cond, col, lab in (("plain", S.PRIMARY, "plain MPC"), ("aware", S.GREEN, "+ rotate-to-look")):
    g = np.array([gain_ci(cells[(f, cond)]) for f in fovs])
    ax.errorbar(fovs, g[:, 0], yerr=[g[:, 0] - g[:, 1], g[:, 2] - g[:, 0]], fmt="o-", ms=3.4, lw=1.1, capsize=1.6, color=col, label=lab, zorder=4)
ax.axhline(0, color=S.LINE, lw=0.7, ls="--", zorder=1)
ax.set_xticks(fovs); ax.set_xticklabels([str(f) for f in fovs], fontsize=6.8, rotation=45)
ax.set_xlabel("field of view (deg)", fontsize=7.2, labelpad=1.5); ax.set_ylabel("gain (MPC − reactive)", fontsize=7.2, labelpad=1.5)
ax.tick_params(length=2, pad=1.5, labelsize=6.8)
ax.set_ylim(-0.25, 0.56); ax.legend(fontsize=6.2, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03), handlelength=1.1, handletextpad=0.4, columnspacing=0.8, borderaxespad=0.0)
fig.text(0.02, 0.97, "(a)  Gain tracks coverage", fontsize=7.6, fontweight="bold", color=S.INK, va="top")

ax = fig.add_axes([0.62, 0.20, 0.36, 0.62]); S.tidy(ax)
det = [np.mean([v["pre_commit_detected"] for v in cells[(f, "plain")]["mpc"]["visibility"]]) for f in fovs]
inview = [np.mean([v["frac_steps_seen_before_tc"] for v in cells[(f, "plain")]["mpc"]["visibility"]]) for f in fovs]
succ_vis = []
for f in fovs:
    vis = [v for v in cells[(f, "plain")]["mpc"]["visibility"] if v["stratum"] == "visible"]
    succ_vis.append(np.mean([v["success"] for v in vis]) if vis else np.nan)
ax.plot(fovs, det, "s-", ms=3.2, lw=1.0, color=S.MUTED, label="detected before deadline")
ax.plot(fovs, inview, "o-", ms=3.2, lw=1.0, color=S.ACCENT, label="fraction of time in view")
ax.plot(fovs, succ_vis, "^-", ms=3.4, lw=1.0, color=S.PRIMARY, label="MPC success | in view now")
ax.set_ylim(0, 1.05); ax.set_xticks(fovs); ax.set_xticklabels([str(f) for f in fovs], fontsize=6.8, rotation=45)
ax.set_xlabel("field of view (deg)", fontsize=7.2, labelpad=1.5); ax.tick_params(length=2, pad=1.5, labelsize=6.8)
ax.legend(fontsize=6.2, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.93), handlelength=1.4)
fig.text(0.53, 0.97, "(b)  Seen early everywhere; recency is what changes", fontsize=7.6, fontweight="bold", color=S.INK, va="top")
S.save(fig, "fig4_information")
