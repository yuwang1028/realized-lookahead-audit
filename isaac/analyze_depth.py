"""Depth-FOV (observability deficit) analysis against the pre-registration.

Reads results/isaac_q1_op{i}_lidarev.json (lidar, estimated velocity) and
results/isaac_q1_op{i}_depth.json, computes gain = MPC - Reactive per cell,
Δgain = gain_depth - gain_lidar, and applies the PAPER_EVIDENCE thresholds:
  P1: Δgain >= +0.10 at OP3 (idx 2) and OP3b (idx 3)
  P2: |Δgain| <= 0.05 at OP1 (idx 0) and OP2 (idx 1)
  P3: (Rea_lidar - Rea_depth) > (MPC_lidar - MPC_depth) + 0.05 at OP3/OP3b
Legacy privileged-velocity lidar numbers (isaac_q1_op{i}.json) are shown as
a reference row only.
"""
import json
import os
import sys

HERE = os.path.dirname(__file__)
R = os.path.join(HERE, "..", "results")
OPS = {0: "OP1", 1: "OP2", 2: "OP3", 3: "OP3b", 4: "OP4"}


def load(i, tag):
    p = os.path.join(R, f"isaac_q1_op{i}{tag}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def fmt(c):
    s = f"{c['success']:.2f} [{c['ci'][0]:.2f},{c['ci'][1]:.2f}]"
    if "collision" in c:   # newer runs record the failure breakdown
        s += f" c{c['collision']:.2f}/t{c['timeout']:.2f}"
    return s


def main():
    rows = {}
    print(f"{'OP':5s} {'sensor':9s} {'reactive':20s} {'mpc':20s} {'gain':>6s}")
    for i, name in OPS.items():
        for tag, lab in (("", "lidar-PRIV"), ("_lidarev", "lidar-ev"), ("_depth", "depth")):
            d = load(i, tag)
            if d is None:
                continue
            g = d["mpc"]["success"] - d["reactive"]["success"]
            rows[(i, lab)] = d
            print(f"{name:5s} {lab:9s} {fmt(d['reactive']):20s} {fmt(d['mpc']):20s} {g:+.2f}")

    def gain(i, lab):
        d = rows.get((i, lab)); return None if d is None else d["mpc"]["success"] - d["reactive"]["success"]
    def succ(i, lab, c):
        d = rows.get((i, lab)); return None if d is None else d[c]["success"]

    print("\n=== pre-registered checks (lidar-ev vs depth) ===")
    dg = {i: (gain(i, "depth") - gain(i, "lidar-ev"))
          if gain(i, "depth") is not None and gain(i, "lidar-ev") is not None else None
          for i in OPS}
    for i, name in OPS.items():
        if dg[i] is not None:
            print(f"{name}: Δgain = {dg[i]:+.2f}")

    def ok(v): return "PASS" if v else "FAIL"
    if dg[2] is not None and dg[3] is not None:
        p1 = dg[2] >= 0.10 and dg[3] >= 0.10
        print(f"P1 (Δgain ≥ +0.10 at OP3 & OP3b): {ok(p1)}")
    if dg[0] is not None and dg[1] is not None:
        p2 = abs(dg[0]) <= 0.05 and abs(dg[1]) <= 0.05
        conf = dg[0] >= 0.10 or dg[1] >= 0.10
        print(f"P2 (|Δgain| ≤ 0.05 at OP1 & OP2): {ok(p2)}"
              + ("  ** CONFOUND: head-on gain rose ≥ +0.10 — P1 not attributable **" if conf else ""))
    for i in (2, 3):
        if all(succ(i, l, c) is not None for l in ("lidar-ev", "depth") for c in ("reactive", "mpc")):
            rd = succ(i, "lidar-ev", "reactive") - succ(i, "depth", "reactive")
            md = succ(i, "lidar-ev", "mpc") - succ(i, "depth", "mpc")
            print(f"P3 @{OPS[i]}: reactive drop {rd:+.2f} vs MPC drop {md:+.2f} -> "
                  f"{ok(rd > md + 0.05)}")


if __name__ == "__main__":
    main()
