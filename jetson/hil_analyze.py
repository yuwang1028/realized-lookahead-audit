"""Analyze hardware-in-the-loop K x f results against the pre-registration.

Because every cell runs the SAME episode seeds, the right test for
"K2 beats K1" is a PAIRED bootstrap over episodes of the per-episode
success difference, not a comparison of two marginal CIs. Reports, per
budget: mechanism check (P-HIL1), direction (P-HIL2), paired significance
(P-HIL3), and writes the verdict lines the paper text will quote.
"""
import argparse
import json

import numpy as np


def paired_boot(a, b, n_boot=10_000, seed=0):
    """95% CI of mean(b - a) over paired episodes."""
    rng = np.random.default_rng(seed)
    d = np.asarray(b) - np.asarray(a)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", type=str, required=True)
    args = ap.parse_args()
    J = json.load(open(args.inp))
    cells = {(c["budget_ms"], c["K"]): c for c in J["cells"]}
    budgets = sorted({b for b, _ in cells})

    for B in budgets:
        print(f"\n=== budget {B:.0f} ms/step  (device {J['device']}) ===")
        Ks = sorted(k for b, k in cells if b == B)
        for K in Ks:
            c = cells[(B, K)]
            print(f"K={K}: success {c['success']['mean']:.3f} "
                  f"[{c['success']['ci95'][0]:.3f},{c['success']['ci95'][1]:.3f}]  "
                  f"coll {c['collision']['mean']:.3f}  lat p50 {c['latency_ms']['p50']:.1f}ms  "
                  f"hold {c['hold_steps']['mean']:.2f} -> {c['effective_hz']:.1f} Hz  n={c['n']}")

        # P-HIL1 mechanism: holds ~ K (only meaningful when B ~ single-model latency)
        if 1 in Ks:
            print("P-HIL1 (hold ≈ K):", ", ".join(
                f"K{K} hold {cells[(B,K)]['hold_steps']['mean']:.2f}"
                f"{' OK' if abs(cells[(B,K)]['hold_steps']['mean']-K)<=0.5 else ' DEVIATES'}"
                for K in Ks))

        # P-HIL2/3: paired differences vs K=1
        if 1 in Ks:
            s1 = [e["success"] for e in cells[(B, 1)]["episodes"]]
            c1 = [e["collision"] for e in cells[(B, 1)]["episodes"]]
            for K in Ks:
                if K == 1:
                    continue
                sK = [e["success"] for e in cells[(B, K)]["episodes"]]
                cK = [e["collision"] for e in cells[(B, K)]["episodes"]]
                n = min(len(s1), len(sK))
                ds, lo, hi = paired_boot(s1[:n], sK[:n])
                dc, clo, chi = paired_boot(c1[:n], cK[:n])
                sig = "SIGNIFICANT (CI excludes 0)" if lo > 0 else "not significant"
                print(f"P-HIL2/3  K{K} − K1 (paired, n={n}): success {ds:+.3f} "
                      f"[{lo:+.3f},{hi:+.3f}] -> {sig};  collision {dc:+.3f} "
                      f"[{clo:+.3f},{chi:+.3f}]")


if __name__ == "__main__":
    main()
