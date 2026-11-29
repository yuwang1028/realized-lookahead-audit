"""Analysis of the commitment x latency factorial, exactly as
pre-registered: per-cell paired gains, the difference-in-differences I
with seed-level bootstrap, additive-vs-interaction OLS on cell means
with seed-bootstrapped interaction coefficient, and robustness at other
tau_H. Usage: python scripts/factorial_dtau_analyze.py [results/factorial_dtau.json]
"""
import json
import sys

import numpy as np

P = sys.argv[1] if len(sys.argv) > 1 else "results/factorial_dtau.json"
D = json.load(open(P))
rng = np.random.default_rng(0)
DS = sorted({c["d_commit"] for c in D.values()}); TS = sorted({c["tau"] for c in D.values()})
BASES = ["vfh_hold", "vfh_blind", "vo"]


def cell(d, t):
    return D[f"d{d:.2f}_tau{t:.1f}"]


def gain_eps(d, t, b):
    c = cell(d, t); return np.array(c["mpc"]["episodes"]) - np.array(c[b]["episodes"])


def boot_mean(x, B=20000):
    bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1); return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


print(f"cells: {len(D)}  d_commit levels {DS}  tau levels {TS}  n per cell {len(cell(DS[0],TS[0])['mpc']['episodes'])}\n")
for b in BASES:
    print(f"=== gain surface, MPC − {b} (paired mean [95%]) ===")
    hdr = "d / tau"
    print(f"{hdr:>8} " + " ".join(f"{t:>20.1f}" for t in TS))
    for d in DS:
        row = []
        for t in TS:
            m, lo, hi = boot_mean(gain_eps(d, t, b)); row.append(f"{m:+.2f} [{lo:+.2f},{hi:+.2f}]")
        print(f"{d:>8.2f} " + " ".join(f"{r:>20s}" for r in row))
    print(f"   MPC success:      " + " | ".join(f"tau {t:.1f}: " + "/".join(f"{cell(d,t)['mpc']['success']:.2f}" for d in DS) for t in TS))
    print(f"   {b:9s} success: " + " | ".join(f"tau {t:.1f}: " + "/".join(f"{cell(d,t)[b]['success']:.2f}" for d in DS) for t in TS))

    dL, dH, tL = DS[0], DS[-1], TS[0]
    print(f"\n   difference-in-differences I = [Δ(dH,τH)−Δ(dH,τL)] − [Δ(dL,τH)−Δ(dL,τL)], dL={dL}, dH={dH}, τL={tL}:")
    for tH in TS[1:]:
        per_seed = (gain_eps(dH, tH, b) - gain_eps(dH, tL, b)) - (gain_eps(dL, tH, b) - gain_eps(dL, tL, b))
        m, lo, hi = boot_mean(per_seed)
        tag = "PRIMARY" if abs(tH - 0.5) < 1e-9 else "robustness"
        print(f"     τH={tH:.1f}: I = {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  ({tag}; {'excludes 0' if lo > 0 or hi < 0 else 'includes 0'})")

    # additive vs interaction OLS on the 16 cell means, seed-bootstrapped interaction coefficient
    def fit_coef(seed_idx=None):
        X, y = [], []
        for d in DS:
            for t in TS:
                g = gain_eps(d, t, b); g = g if seed_idx is None else g[seed_idx]
                X.append([1, d, t, d * t]); y.append(g.mean())
        X, y = np.array(X), np.array(y)
        bi = np.linalg.lstsq(X, y, rcond=None)[0]
        ba = np.linalg.lstsq(X[:, :3], y, rcond=None)[0]
        r2 = lambda Xm, bb: 1 - ((y - Xm @ bb) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        return bi[3], r2(X, bi), r2(X[:, :3], ba)
    n = len(gain_eps(DS[0], TS[0], b))
    coefs = np.array([fit_coef(rng.integers(0, n, n))[0] for _ in range(2000)])
    c0, r2i, r2a = fit_coef()
    print(f"   OLS on 16 cell means: R² additive {r2a:.3f}, with d·τ {r2i:.3f}; d·τ coefficient {c0:+.3f} "
          f"[{np.percentile(coefs,2.5):+.3f}, {np.percentile(coefs,97.5):+.3f}] (seed bootstrap)\n")
