"""Experiment C3-B analysis (registered 2026-11-20): R1/R2/R3 against the NEW 11-bank closed-loop
order; gamma per arm; episode-cluster bootstrap (20k). Inputs: isaac/results/c3_bank11_op{3b,4}.json,
isaac/results/c3_bank11_cl_op4.json. Usage: python scripts/c3_bank11_analyze.py [--B 20000]"""
import json, os, sys, argparse, itertools
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "isaac", "results")
NAMES = ["mpc", "dwa", "vo", "reactive"]

def outcome(o, kind): return None if o is None else (1 - int(o["collided"]) if kind == "collision" else (-1.0 if o["collided"] else float(o["progress"])))  # paper definition
def rows(D, hold, mu, kind):
    out = []
    for b in D["base"]:
        if b.get("skipped"): continue
        q = {int(a): outcome(o, kind) for a, o in b["outcomes"][hold][mu].items()}; v = [x for x in q.values() if x is not None]
        if not v: continue
        out.append({"ep": b["ep"], "spread": max(v) > min(v), **{n: (None if q[b["choices"][n]] is None else max(v) - q[b["choices"][n]]) for n in NAMES}})
    return out
def cluster_boot(rs, B, seed=0):
    ok = [r for r in rs if all(r[n] is not None for n in NAMES)]
    E = np.asarray([r["ep"] for r in ok]); M = np.stack([np.asarray([r[n] for r in ok], float) for n in NAMES])
    ue = np.unique(E); idx = [np.flatnonzero(E == e) for e in ue]; rng = np.random.default_rng(seed); out = []
    for _ in range(B):
        sel = np.concatenate([idx[p] for p in rng.integers(0, len(ue), len(ue))]); out.append(M[:, sel].mean(axis=1))
    return M.mean(axis=1), np.asarray(out), len(ok), len(ue)
def gamma(regret_vec, cl_order):
    """Goodman-Kruskal gamma between regret order (lower better) and closed-loop order (list, best first), ties dropped."""
    c = d = 0
    for i, j in itertools.combinations(range(len(NAMES)), 2):
        ri, rj = regret_vec[i], regret_vec[j]
        if ri == rj: continue
        better_reg = i if ri < rj else j; better_cl = i if cl_order.index(NAMES[i]) < cl_order.index(NAMES[j]) else j
        c += better_reg == better_cl; d += better_reg != better_cl
    return (c - d) / (c + d) if c + d else float("nan")

ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=20000); args = ap.parse_args()
CL = json.load(open(os.path.join(R, "c3_bank11_cl_op4.json")))["cells"]
cl_succ = {n: CL[n]["success"] for n in NAMES}; cl_order = sorted(NAMES, key=lambda n: -cl_succ[n])
print("closed-loop (11-bank, OP4):", {n: round(cl_succ[n], 2) for n in NAMES}, "order", cl_order)
reactive_last_cl = cl_order[-1] == "reactive"
rep = {"closed_loop": cl_succ, "order": cl_order, "R1_applicable": reactive_last_cl, "arms": {}}
for opn, f in (("OP3b", "c3_bank11_op3b.json"), ("OP4", "c3_bank11_op4.json")):
    D = json.load(open(os.path.join(R, f)))
    for hold in ("2s", "native"):
        for mu in ("mpc", "reactive"):
            for kind in ("collision", "progress"):
                rs = rows(D, hold, mu, kind); sp = float(np.mean([r["spread"] for r in rs])) if rs else float("nan")
                key = f"{opn}/{hold}/{mu}/{kind}"; rec = {"n_states": len(rs), "spread": sp}
                if opn == "OP4" and rs:
                    m, bs, n, ne = cluster_boot(rs, args.B)
                    k = NAMES.index("reactive"); p_last = float(np.mean([all(b[k] > b[j] for j in range(4) if j != k) for b in bs]))
                    g = gamma(m, cl_order); gb = [gamma(b, cl_order) for b in bs]
                    rec.update({"mean_regret": dict(zip(NAMES, map(float, m))), "n_paired": n, "n_clusters": ne, "p_reactive_last": p_last,
                                "gamma": g, "gamma_ci": [float(np.nanpercentile(gb, 2.5)), float(np.nanpercentile(gb, 97.5))]})
                rep["arms"][key] = rec
                print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items() if k != "mean_regret"}, rec.get("mean_regret") and {n: round(v, 2) for n, v in rec["mean_regret"].items()})
A2 = rep["arms"].get("OP4/2s/mpc/collision", {}); A5 = rep["arms"].get("OP4/native/mpc/collision", {})
R1 = (None if not reactive_last_cl else (A2.get("p_reactive_last", 1) < 0.10 and A5.get("p_reactive_last", 0) > 0.50))
R2 = rep["arms"]["OP3b/native/mpc/collision"]["spread"] < 0.20; R3 = rep["arms"]["OP4/native/mpc/collision"]["spread"] > 0.20
rep["verdicts"] = {"R1": "NOT APPLICABLE (reactive not last in closed loop)" if R1 is None else ("PASS" if R1 else "FAIL"), "R2": "PASS" if R2 else "FAIL", "R3": "PASS" if R3 else "FAIL"}
print("VERDICTS", rep["verdicts"]); json.dump(rep, open(os.path.join(R, "c3_bank11_analysis.json"), "w"), indent=1)
