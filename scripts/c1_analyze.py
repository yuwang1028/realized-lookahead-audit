"""Experiment C1 — paired analysis of Rd vs R0 (PAPER_EVIDENCE 2026-11-17).
Per head: Δ_residual = success(Rd) − success(R0), same-seed paired, 20k paired bootstrap 95% CI; wins/losses/ties;
collision/timeout decomposition; episode-level SD of the paired difference; for the pilot, the n giving a 95% CI
half-width ≤ 0.08 at the observed SD. Heads are reported separately, never pooled.
Usage: python scripts/c1_analyze.py isaac/results/c1_pilot_s1.json [more json files]"""
import json, sys
import numpy as np
for f in sys.argv[1:]:
    d = json.load(open(f))
    if "Rd" not in d or "R0" not in d:
        print(f, "cells present:", list(d)); continue
    a = {e["seed"]: e for e in d["Rd"]["episodes"]}; b = {e["seed"]: e for e in d["R0"]["episodes"]}
    seeds = sorted(set(a) & set(b)); assert len(seeds) == len(a) == len(b), "unpaired seeds"
    def pair(k): return np.array([a[s][k] - b[s][k] for s in seeds])
    diff = pair("success"); n = len(diff); rng = np.random.default_rng(0)
    boots = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(20000)]); lo, hi = np.percentile(boots, [2.5, 97.5])
    sd = diff.std(ddof=1); n_target = int(np.ceil((1.96 * sd / 0.08) ** 2))
    print(f"== {f}  n={n} seeds {seeds[0]}..{seeds[-1]}")
    print(f"   success Rd {d['Rd']['success']:.3f}  R0 {d['R0']['success']:.3f}  Δ_residual {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  wins {int((diff>0).sum())} losses {int((diff<0).sum())} ties {int((diff==0).sum())}")
    print(f"   collision Rd {d['Rd']['collision']:.2f} R0 {d['R0']['collision']:.2f} (Δ {pair('collision').mean():+.3f});  timeout Rd {d['Rd']['timeout']:.2f} R0 {d['R0']['timeout']:.2f} (Δ {pair('timeout').mean():+.3f})")
    print(f"   paired-diff SD {sd:.3f}; discordant episodes {int((diff!=0).sum())}/{n}; n for CI half-width ≤ 0.08: {n_target}; for ≤ 0.05: {int(np.ceil((1.96*sd/0.05)**2))}")
    for k in ("fallback_rate", "escape_rate", "gated_frac", "gate_disagree_rate"):
        if k in d["Rd"]: print(f"   {k}: Rd {d['Rd'][k]:.3f}  R0 {d['R0'][k]:.3f}")
