"""Experiment A — pre-registered analysis (PAPER_EVIDENCE 2026-11-10).
Per operating point: fixed-continuation action regret per planner (binary
collision-free Q under mu1 = MPC, primary), secondary regrets (mu2 =
reactive, safety margin, goal progress), episode-cluster bootstrap CIs,
RQ-A1 ordering with pairwise paired differences, RQ-A3 Rd vs risk head,
RQ-A4 mu-sensitivity, and the delay-conditioned analysis (oracle value and
per-planner regret after 1 and 2 replan periods). Nothing here is tuned.
Usage: python scripts/exp_a_analyze.py isaac/results/exp_a_op3b.json"""
import json, sys
import numpy as np

P = sys.argv[1]; D = json.load(open(P)); PR = [0, 1, 2, 3, 4, 5, 6]
import fresh_choices; print("fresh reactive choices applied:", fresh_choices.apply(D))
NAMES = ["mpc", "vo", "dwa", "reactive", "rd", "riskhead"]
base = [b for b in D["base"] if not b.get("skipped")]
print(f"== {D.get('op')}  states {len(base)} (skipped {len(D['base']) - len(base)})  sampling {D.get('sampling')}")


def Q(b, mu, key="collided"):
    return {a: (None if b["outcomes"][mu][str(a)] is None else (1 - int(b["outcomes"][mu][str(a)][key]) if key == "collided" else b["outcomes"][mu][str(a)][key])) for a in PR}


def regret_rows(states, mu="mpc", key="collided"):
    rows = []
    for b in states:
        q = Q(b, mu, key); vals = [v for v in q.values() if v is not None]
        if not vals: continue
        best = max(vals); r = {"ep": b["ep"], "stratum": b["stratum"], "spread": best - min(vals) > 0}
        for n in NAMES:
            a = b["choices"][n]; r[n] = None if q[a] is None else best - q[a]
        rows.append(r)
    return rows


def cluster_ci(vals, eps, B=20000, seed=0):
    vals = np.asarray(vals, float); eps = np.asarray(eps); ue = np.unique(eps); idx = [np.flatnonzero(eps == e) for e in ue]
    rng = np.random.default_rng(seed); ms = []
    for _ in range(B):
        pick = rng.integers(0, len(ue), len(ue)); sel = np.concatenate([idx[p] for p in pick]); ms.append(vals[sel].mean())
    return vals.mean(), np.percentile(ms, 2.5), np.percentile(ms, 97.5)


def report(rows, label, unit=""):
    print(f"\n[{label}] n={len(rows)}")
    for n in NAMES:
        v = [r[n] for r in rows if r[n] is not None]; e = [r["ep"] for r in rows if r[n] is not None]
        m, lo, hi = cluster_ci(v, e); print(f"  {n:9s} regret {m:.3f}{unit} [{lo:.3f},{hi:.3f}]  chose-oracle {np.mean([x == 0 for x in v]):.2f}")
    print("  paired differences (episode-cluster CI):")
    for a, b in (("rd", "riskhead"), ("mpc", "riskhead"), ("rd", "mpc"), ("vo", "mpc"), ("reactive", "mpc"), ("dwa", "mpc")):
        v = [r[a] - r[b] for r in rows if r[a] is not None and r[b] is not None]; e = [r["ep"] for r in rows if r[a] is not None and r[b] is not None]
        m, lo, hi = cluster_ci(v, e); print(f"    {a:8s} - {b:8s} {m:+.3f} [{lo:+.3f},{hi:+.3f}]  wins {sum(x < 0 for x in v)} losses {sum(x > 0 for x in v)}")


rows1 = regret_rows(base, "mpc"); spread1 = [r for r in rows1 if r["spread"]]
print(f"spread under mu1 in {len(spread1)}/{len(rows1)} states; by stratum " + str({s: f"{sum(1 for r in spread1 if r['stratum']==s)}/{sum(1 for r in rows1 if r['stratum']==s)}" for s in ("S0", "S1", "S2")}))
report(rows1, "RQ-A1 primary: safety regret, mu1 = MPC, ALL states")
report(spread1, "RQ-A1 primary: safety regret, mu1 = MPC, SPREAD states")
for s in ("S0", "S1", "S2"):
    sub = [r for r in spread1 if r["stratum"] == s]
    if len(sub) >= 5: report(sub, f"RQ-A1 by stratum {s} (spread states)")
rows2 = regret_rows(base, "reactive"); report([r for r in rows2 if r["spread"]], "secondary: safety regret, mu2 = reactive, spread states")
rm = regret_rows(base, "mpc", "min_margin"); report([r for r in rm if r["spread"]], "secondary: margin regret (m), mu1, spread states", " m")
rp = regret_rows(base, "mpc", "progress"); report([r for r in rp if r["spread"]], "secondary: progress regret (m), mu1, spread states", " m")
# RQ-A4 mu sensitivity
diff = []; by_s = {}
for b in base:
    q1, q2 = Q(b, "mpc"), Q(b, "reactive")
    if any(v is None for v in list(q1.values()) + list(q2.values())): continue
    o1 = {a for a in PR if q1[a] == max(q1.values())}; o2 = {a for a in PR if q2[a] == max(q2.values())}
    d = o1 != o2; diff.append(d); by_s.setdefault(b["stratum"], []).append(d)
print(f"\n[RQ-A4] oracle set differs between mu1 and mu2 in {np.mean(diff):.2f} of states; by stratum " + str({s: f"{np.mean(v):.2f} (n={len(v)})" for s, v in by_s.items()}))
m1 = {n: np.mean([r[n] for r in spread1 if r[n] is not None]) for n in NAMES}; m2 = {n: np.mean([r[n] for r in rows2 if r["spread"] and r[n] is not None]) for n in NAMES}
o1 = sorted(NAMES, key=lambda n: m1[n]); o2 = sorted(NAMES, key=lambda n: m2[n])
print(f"  planner order by regret, mu1: {o1}\n  planner order by regret, mu2: {o2}")
# Delay-conditioned analysis
if D.get("delay"):
    idx = {b["state_idx"]: b for b in base}
    print(f"\n[Delay] selection {D.get('delay_selection')}")
    for d in ("1", "2"):
        V0, Vd, eps, allc, rg = [], [], [], [], {n: [] for n in NAMES}
        for rec in D["delay"]:
            run = rec["runs"].get(d)
            if not run or run.get("ended"): continue
            b = idx[rec["state_idx"]]; q0 = Q(b, "mpc"); qd = {a: (None if run["outcomes"][str(a)] is None else 1 - int(run["outcomes"][str(a)]["collided"])) for a in PR}
            v0 = max(v for v in q0.values() if v is not None); vd_vals = [v for v in qd.values() if v is not None]
            if not vd_vals: continue
            vd = max(vd_vals); V0.append(v0); Vd.append(vd); eps.append(b["ep"]); allc.append(vd == 0)
            for n in NAMES:
                a = run["choices"][n]
                if qd[a] is not None: rg[n].append((vd - qd[a], b["ep"]))
        if not V0: continue
        m, lo, hi = cluster_ci(np.array(Vd) - np.array(V0), eps)
        print(f"  delay {d} period(s): n={len(V0)}  oracle value {np.mean(V0):.3f} -> {np.mean(Vd):.3f}  change {m:+.3f} [{lo:+.3f},{hi:+.3f}]  states with NO safe action after delay {np.mean(allc):.2f}")
        for n in NAMES:
            v = [x for x, _ in rg[n]]; e = [y for _, y in rg[n]]; mm, l, h = cluster_ci(v, e)
            print(f"      {n:9s} regret at delayed state {mm:.3f} [{l:.3f},{h:.3f}]")
