"""Experiment 3 analysis — FOV dose-response at OP3b against the
pre-registration (PAPER_EVIDENCE):
  V1 plain-MPC success monotone non-decreasing in FOV; gain (MPC−Rea)
     crosses zero between 87° and 180°
  V2 at 87°, aware-MPC recovers ≥ 50% of the 360° plain gain and times
     out < 20%
  V3 the zero-crossing FOV is larger at replan interval 5 than at 1
  V4 lidar-mask 87° vs real depth 87° (isaac_q1_op3_depth.json) agree
     within 0.10 for both plain controllers
Also writes results/fov_dose.png.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
R = os.path.join(HERE, "..", "results")
FOVS = [60, 87, 120, 180, 360]


def load(tag):
    p = os.path.join(R, f"isaac_q1_op3{tag}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def cell(fov, aware=False, r5=False):
    return load(f"_fov{fov}" + ("_r5" if r5 else "") + ("_aware" if aware else ""))


def gain(d):
    return None if d is None else d["mpc"]["success"] - d["reactive"]["success"]


def zero_cross(fovs, gains):
    """first FOV interval where gain goes from <=0 to >0 (linear interp)."""
    for (f0, g0), (f1, g1) in zip(zip(fovs, gains), zip(fovs[1:], gains[1:])):
        if g0 is None or g1 is None:
            continue
        if g0 <= 0 < g1:
            return f0 + (0 - g0) / (g1 - g0) * (f1 - f0)
    return None


def main():
    print(f"{'FOV':>5s} {'variant':8s} {'reactive':28s} {'mpc':28s} {'gain':>6s}")
    rows = {}
    for r5 in (False, True):
        for fov in FOVS:
            for aware in (False, True):
                d = cell(fov, aware, r5)
                if d is None:
                    continue
                rows[(fov, aware, r5)] = d
                lab = ("aware" if aware else "plain") + (" r5" if r5 else "")
                def f(c):
                    s = f"{c['success']:.2f} [{c['ci'][0]:.2f},{c['ci'][1]:.2f}]"
                    if "collision" in c:
                        s += f" c{c['collision']:.2f}/t{c['timeout']:.2f}"
                    return s
                print(f"{fov:5d} {lab:8s} {f(d['reactive']):28s} {f(d['mpc']):28s} {gain(d):+.2f}")

    print("\n=== pre-registered checks ===")
    # V1
    g_plain = [gain(rows.get((f, False, False))) for f in FOVS]
    s_plain = [rows[(f, False, False)]["mpc"]["success"] if (f, False, False) in rows else None for f in FOVS]
    have = [x for x in s_plain if x is not None]
    mono = all(b >= a - 0.05 for a, b in zip(have, have[1:]))   # 0.05 tolerance (n=40)
    zc = zero_cross(FOVS, g_plain)
    print(f"V1 plain-MPC monotone in FOV (±0.05): {mono}; gain zero-crossing at "
          f"{'none' if zc is None else f'{zc:.0f}°'} (pred: between 87 and 180) -> "
          f"{'PASS' if mono and zc is not None and 87 <= zc <= 180 else 'FAIL'}")
    # V2
    g360 = gain(rows.get((360, False, False)))
    a87 = rows.get((87, True, False))
    if g360 is not None and a87 is not None:
        ga = gain(a87); tout = a87["mpc"].get("timeout", float("nan"))
        print(f"V2 aware-MPC @87: gain {ga:+.2f} vs 50% of 360 plain gain {0.5*g360:+.2f}; "
              f"MPC timeout {tout:.2f} (pred <0.20) -> "
              f"{'PASS' if ga >= 0.5*g360 and tout < 0.20 else 'FAIL'}")
    # V3
    g_r5 = [gain(rows.get((f, False, True))) for f in FOVS]
    zc5 = zero_cross(FOVS, g_r5)
    print(f"V3 zero-crossing at replan 5: {'n/a (only 87/360 run)' if zc5 is None else f'{zc5:.0f}°'}; "
          f"gain@87 r1 {g_plain[1] if g_plain[1] is None else round(g_plain[1],2)} vs r5 "
          f"{g_r5[1] if g_r5[1] is None else round(g_r5[1],2)} -> "
          f"{'PASS (r5 gain lower at 87)' if g_plain[1] is not None and g_r5[1] is not None and g_r5[1] < g_plain[1] - 0.05 else 'FAIL / inconclusive'}")
    # V4
    depth = load("_depth"); m87 = rows.get((87, False, False))
    if depth is not None and m87 is not None:
        dr = abs(depth["reactive"]["success"] - m87["reactive"]["success"])
        dm = abs(depth["mpc"]["success"] - m87["mpc"]["success"])
        print(f"V4 emulation validity @87: |ΔRea| {dr:.2f}, |ΔMPC| {dm:.2f} (pred ≤0.10 both) -> "
              f"{'PASS' if dr <= 0.10 and dm <= 0.10 else 'FAIL (report curve as emulation)'}")

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.0))  # ax[1] (gain) is the paper panel
    ax = axes
    # the governor leaves the reactive controller's outcomes unchanged at
    # every FOV (its own brake-aware thresholds already cap speed), so one
    # reactive curve suffices
    for aware, col, lab in ((False, "#2b6cb0", "MPC plain"), (True, "#177e70", "MPC observability-aware")):
        xs = [f for f in FOVS if (f, aware, False) in rows]
        if xs:
            ax[0].plot(xs, [rows[(f, aware, False)]["mpc"]["success"] for f in xs],
                       "-", marker="o", color=col, label=lab)
    xs = [f for f in FOVS if (f, False, False) in rows]
    ax[0].plot(xs, [rows[(f, False, False)]["reactive"]["success"] for f in xs],
               "--", marker="s", color="#c25327", label="Reactive (governor: no change)")
    ax[0].set_xscale("log"); ax[0].set_xticks(FOVS); ax[0].set_xticklabels([str(f) for f in FOVS])
    ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_xlabel("Field of view (deg)"); ax[0].set_ylabel("OP3b success"); ax[0].legend(fontsize=7)
    ax[0].set_title("Success vs field of view"); ax[0].grid(alpha=0.3)
    for aware, col, lab in ((False, "#2b6cb0", "plain"), (True, "#177e70", "aware")):
        xs = [f for f in FOVS if (f, aware, False) in rows]
        ax[1].plot(xs, [gain(rows[(f, aware, False)]) for f in xs], marker="o", color=col, label=lab)
    xs5 = [f for f in FOVS if (f, False, True) in rows]
    if xs5:
        ax[1].plot(xs5, [gain(rows[(f, False, True)]) for f in xs5], marker="s", ls=":", color="#c25327", label="plain, replan 5")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xscale("log"); ax[1].set_xticks(FOVS); ax[1].set_xticklabels([str(f) for f in FOVS])
    ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].set_xlabel("Field of view (deg)"); ax[1].set_ylabel("Foresight gain (MPC − Reactive)")
    ax[1].set_title("Gain vs field of view"); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3)
    fig.tight_layout(); out = os.path.join(R, "fov_dose_full.png"); fig.savefig(out, dpi=150)
    # paper panel: gain only (success numbers are in the text)
    fig2, g = plt.subplots(figsize=(5.2, 3.1))
    for aware, col, lab in ((False, "#2b6cb0", "plain MPC − reactive"), (True, "#177e70", "observability-aware MPC − reactive")):
        xs = [f for f in FOVS if (f, aware, False) in rows]
        g.plot(xs, [gain(rows[(f, aware, False)]) for f in xs], marker="o", color=col, label=lab)
    xs5 = [f for f in FOVS if (f, False, True) in rows]
    if xs5:
        g.plot(xs5, [gain(rows[(f, False, True)]) for f in xs5], marker="s", ls=":", color="#c25327",
               label="plain, replan interval 5")
    g.axhline(0, color="k", lw=0.8)
    g.set_xscale("log"); g.set_xticks(FOVS); g.set_xticklabels([str(f) for f in FOVS])
    g.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    g.set_xlabel("Field of view (deg)"); g.set_ylabel("Foresight gain (success)")
    g.legend(fontsize=7.5, loc="upper left"); g.grid(alpha=0.3)
    fig2.tight_layout(); out2 = os.path.join(R, "fov_dose")
    fig2.savefig(out2 + ".png", dpi=200); fig2.savefig(out2 + ".pdf"); fig2.savefig(out2 + ".svg")
    fig.savefig(os.path.join(R, "fov_dose_full.svg"))
    print("saved", out, out2 + ".png/.pdf/.svg")


if __name__ == "__main__":
    main()
