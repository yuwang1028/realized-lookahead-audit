"""Amendment A3 (registered 2026-11-20): recompute the OP4 protocol table (Experiments A/B, all eight
arms) with the hold-aware reactive planner's FRESH rotation direction at the states where the recorded
choice carried a direction over from an earlier rollout. Original and corrected side by side."""
import json, os, itertools
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "isaac", "results")
NAMES = ["mpc", "dwa", "vo", "reactive"]; CL_ORDER = ["mpc", "dwa", "vo", "reactive"]; PR = [0, 1, 2, 3, 4, 5, 6]
A = json.load(open(os.path.join(R, "exp_a_op4.json"))); B = json.load(open(os.path.join(R, "exp_b_op4_native.json")))
A3 = json.load(open(os.path.join(R, "exp_a_op3b.json")))
ch = {b["state_idx"]: dict(b["choices"]) for b in A["base"] if not b.get("skipped")}; ep = {b["state_idx"]: b["ep"] for b in A["base"] if not b.get("skipped")}
fresh = {}
for b in A["base"]:
    if b.get("skipped"): continue
    c = dict(b["choices"])
    if c["reactive"] in (5, 6): c["reactive"] = 5 if b["vec"][1] > 0 else 6
    fresh[b["state_idx"]] = c
changed = [i for i in ch if ch[i]["reactive"] != fresh[i]["reactive"]]
print("OP4 states with a carried-over direction:", len(changed), "of", len(ch), "(OP3b:", sum(1 for b in A3["base"] if not b.get("skipped") and b["choices"]["reactive"] in (5, 6) and b["choices"]["reactive"] != (5 if b["vec"][1] > 0 else 6)), "of 200)")
def val(o, kind): return None if o is None else (1 - int(o["collided"]) if kind == "collision" else (-1.0 if o["collided"] else float(o["progress"])))  # paper definition (exp_b_analyze.py)
def table(base, choices, mu, kind):
    Rg = {n: [] for n in NAMES}; E = []
    for b in base:
        i = b["state_idx"]
        if b.get("skipped") or i not in choices: continue
        q = {a: val(b["outcomes"][mu][str(a)], kind) for a in PR}; v = [x for x in q.values() if x is not None]
        if not v or any(q[choices[i][n]] is None for n in NAMES): continue
        E.append(ep[i])
        for n in NAMES: Rg[n].append(max(v) - q[choices[i][n]])
    return np.stack([np.asarray(Rg[n], float) for n in NAMES]), np.asarray(E)
def gamma(m):
    c = d = 0
    for i, j in itertools.combinations(range(4), 2):
        if m[i] == m[j]: continue
        br = i if m[i] < m[j] else j; bc = i if CL_ORDER.index(NAMES[i]) < CL_ORDER.index(NAMES[j]) else j; c += br == bc; d += br != bc
    return (c - d) / (c + d) if c + d else float("nan")
def boot(M, E, B=20000, seed=0):
    ue = np.unique(E); idx = [np.flatnonzero(E == e) for e in ue]; rng = np.random.default_rng(seed); k = NAMES.index("reactive"); last = 0; gs = []; diffs = []
    for _ in range(B):
        sel = np.concatenate([idx[p] for p in rng.integers(0, len(ue), len(ue))]); mb = M[:, sel].mean(axis=1)
        last += all(mb[k] > mb[j] for j in range(4) if j != k); gs.append(gamma(mb)); diffs.append(mb[k] - mb[0])
    return last / B, (np.nanpercentile(gs, 2.5), np.nanpercentile(gs, 97.5)), (np.percentile(diffs, 2.5), np.percentile(diffs, 97.5))
L = ["arm | n | gamma orig [CI] | gamma fresh [CI] | P(reactive last) orig / fresh | reactive-MPC orig [CI] / fresh [CI]"]
for hold, base in (("2s", A["base"]), ("native", B["base"])):
    for mu in ("mpc", "reactive"):
        for kind in ("collision", "progress"):
            Mo, Eo = table(base, ch, mu, kind); Mf, Ef = table(base, fresh, mu, kind)
            po, go, do = boot(Mo, Eo); pf, gf, df = boot(Mf, Ef)
            L.append(f"{hold}/{mu}/{kind} | {Mo.shape[1]} | {gamma(Mo.mean(1)):+.2f} [{go[0]:+.2f},{go[1]:+.2f}] | {gamma(Mf.mean(1)):+.2f} [{gf[0]:+.2f},{gf[1]:+.2f}] | {po:.3f} / {pf:.3f} | {Mo[3].mean()-Mo[0].mean():+.3f} [{do[0]:+.3f},{do[1]:+.3f}] / {Mf[3].mean()-Mf[0].mean():+.3f} [{df[0]:+.3f},{df[1]:+.3f}]")
            L.append(f"    mean regret orig {dict(zip(NAMES, np.round(Mo.mean(1), 3)))} fresh {dict(zip(NAMES, np.round(Mf.mean(1), 3)))}")
print("\n".join(L)); open(os.path.join(R, "exp_ab_fresh_reactive_audit.txt"), "w").write("\n".join(L) + "\n")
