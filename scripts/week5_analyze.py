"""Week-5 statistics (pre-registered 2026-11-09): per training seed, paired
Rd - Rf (primary), Rd - Rf2, Rd - S1d, difference-in-differences; CP95 per
cell; between-training-seed dispersion of the point estimates reported
separately from episode-level uncertainty; the three seeds are NEVER pooled.
Usage: python scripts/week5_analyze.py [isaac/results]"""
import json, os, sys
import numpy as np
from scipy.stats import beta

R = sys.argv[1] if len(sys.argv) > 1 else "isaac/results"
SEEDS = [1, 2, 3]
D = {s: json.load(open(os.path.join(R, f"diag_week5_s{s}.json"))) for s in SEEDS if os.path.exists(os.path.join(R, f"diag_week5_s{s}.json"))}
REF = json.load(open(os.path.join(R, "diag_week5_ref.json"))) if os.path.exists(os.path.join(R, "diag_week5_ref.json")) else {}


def cp(k, n, a=0.05):
    return (0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)), (1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k))


def arr(src, cell, key="success"):
    d = {e["seed"]: e[key] for e in src[cell]["episodes"]}
    return d


def paired(x, y, B=20000, seed=0):
    sx, sy = arr_or(x), arr_or(y)
    seeds = sorted(set(sx) & set(sy)); a = np.array([sx[s] for s in seeds]); b = np.array([sy[s] for s in seeds])
    rng = np.random.default_rng(seed); d = a - b; bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), int((d > 0).sum()), int((d < 0).sum()), len(d)


def arr_or(x):
    return x


print("cells (CP95):")
for s, src in D.items():
    for c in ("Rd", "Rf", "Rf2"):
        if c in src:
            r = src[c]; k = int(round(r["success"] * r["n"])); lo, hi = cp(k, r["n"])
            print(f"  seed {s} {c:3s} succ {r['success']:.3f} [{lo:.3f},{hi:.3f}] coll {r['collision']:.2f} tout {r['timeout']:.2f} fallback {r.get('fallback_rate', 0):.3f} gated {r.get('gated_frac', 0):.2f} n={r['n']}")
for c in ("S1d", "S1f"):
    if c in REF:
        r = REF[c]; k = int(round(r["success"] * r["n"])); lo, hi = cp(k, r["n"])
        print(f"  analytic {c} succ {r['success']:.3f} [{lo:.3f},{hi:.3f}] coll {r['collision']:.2f} tout {r['timeout']:.2f} n={r['n']}")

print("\nPRIMARY per training seed: paired Rd - Rf (pass = CI lower > 0)")
pts = []
for s, src in D.items():
    if "Rd" in src and "Rf" in src:
        m, lo, hi, w, l, n = paired(arr(src, "Rd"), arr(src, "Rf")); pts.append(m)
        print(f"  seed {s}: {m:+.3f} [{lo:+.3f},{hi:+.3f}] wins {w} losses {l} ties {n - w - l} -> {'PASS' if lo > 0 else 'not passed'}")
if len(pts) > 1:
    print(f"  between-training-seed dispersion of the point estimate: mean {np.mean(pts):+.3f}, range [{min(pts):+.3f}, {max(pts):+.3f}], SD {np.std(pts, ddof=1):.3f} (n_seeds={len(pts)})")

print("\nSECONDARY per training seed:")
for s, src in D.items():
    if "Rd" in src and "Rf2" in src:
        m, lo, hi, w, l, n = paired(arr(src, "Rd"), arr(src, "Rf2"))
        print(f"  seed {s} Rd - Rf2 (distribution-matched frozen): {m:+.3f} [{lo:+.3f},{hi:+.3f}] {w}/{l}")
    if "Rf" in src and "Rf2" in src:
        m, lo, hi, w, l, n = paired(arr(src, "Rf2"), arr(src, "Rf"))
        print(f"  seed {s} Rf2 - Rf (OOD penalty of zeroed inputs): {m:+.3f} [{lo:+.3f},{hi:+.3f}] {w}/{l}")
    if "Rd" in src and "S1d" in REF:
        m, lo, hi, w, l, n = paired(arr(src, "Rd"), arr(REF, "S1d"))
        print(f"  seed {s} Rd - S1d: {m:+.3f} [{lo:+.3f},{hi:+.3f}] {w}/{l}")
    if all(c in src for c in ("Rd", "Rf")) and all(c in REF for c in ("S1d", "S1f")):
        for fz, lab in (("Rf", "Rf"), ("Rf2", "Rf2")):
            if fz not in src:
                continue
            rd, rf, sd, sf = arr(src, "Rd"), arr(src, fz), arr(REF, "S1d"), arr(REF, "S1f")
            seeds = sorted(set(rd) & set(rf) & set(sd) & set(sf))
            did = np.array([(rd[e] - rf[e]) - (sd[e] - sf[e]) for e in seeds]); rng = np.random.default_rng(0)
            bs = did[rng.integers(0, len(did), (20000, len(did)))].mean(1)
            print(f"  seed {s} DiD (Rd - {lab}) - (S1d - S1f): {did.mean():+.3f} [{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}]")
if all(c in REF for c in ("S1d", "S1f")):
    m, lo, hi, w, l, n = paired(arr(REF, "S1d"), arr(REF, "S1f"))
    print(f"  analytic S1d - S1f on this block: {m:+.3f} [{lo:+.3f},{hi:+.3f}] {w}/{l}")

print("\noutcome decomposition per seed (paired Rd - Rf): collision | timeout")
for s, src in D.items():
    if "Rd" in src and "Rf" in src:
        out = []
        for key in ("collision", "timeout"):
            m, lo, hi, w, l, n = paired(arr(src, "Rd", key), arr(src, "Rf", key)); out.append(f"{key} {m:+.3f} [{lo:+.3f},{hi:+.3f}]")
        print(f"  seed {s}: " + " | ".join(out))

# variance split: per-episode Rd-Rf differences across training seeds
if len(D) > 1 and all("Rd" in src and "Rf" in src for src in D.values()):
    eps = sorted(set.intersection(*[set(arr(src, "Rd")) for src in D.values()]))
    M = np.array([[arr(src, "Rd")[e] - arr(src, "Rf")[e] for e in eps] for src in D.values()])   # (seeds, episodes)
    print(f"\nvariance split of per-episode Rd-Rf (seeds x episodes = {M.shape}): between-training-seed SD of episode-mean {M.mean(1).std(ddof=1):.3f}; "
          f"episode-level SE of a 60-episode mean {M.std(ddof=1, axis=1).mean() / np.sqrt(M.shape[1]):.3f}; mean within-episode agreement across seeds {(M == M[0]).all(0).mean():.2f}")
print("\nNOTE: the three training seeds are independent tests and are not pooled; the Week-4b (FAIL), Week-4c (PASS) and frozen (PASS) results stand as recorded.")
