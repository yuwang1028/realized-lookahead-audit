"""C3 action-bank subset audit (registered 2026-11-20): recompute discriminability and the
OP4 hold reversal with the candidate set restricted to subsets of the 7 first-phase primitives.
Offline, existing result files only. MPC continuation, collision outcome."""
import json, os, itertools, sys
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "isaac", "results")
PR = [0, 1, 2, 3, 4, 5, 6]; NAMES = ["mpc", "dwa", "vo", "reactive"]
def load(f): return json.load(open(os.path.join(R, f)))
def q_of(b, mu="mpc"):
    o = b["outcomes"][mu]; return {a: (None if o[str(a)] is None else 1 - int(o[str(a)]["collided"])) for a in PR}
def spread(base, S, mu="mpc"):
    sp = n = 0
    for b in base:
        if b.get("skipped"): continue
        q = q_of(b, mu); v = [q[a] for a in S if q[a] is not None]
        if not v: continue
        n += 1; sp += (max(v) > min(v))
    return sp / n, n
def regret(A, base, S, mu="mpc"):
    ch = {b["state_idx"]: b["choices"] for b in A["base"] if not b.get("skipped")}
    ep = {b["state_idx"]: b["ep"] for b in A["base"] if not b.get("skipped")}
    Rg = {n: [] for n in NAMES}; E = []
    for b in base:
        i = b["state_idx"]
        if b.get("skipped") or i not in ch: continue
        if any(ch[i][n] not in S for n in NAMES): continue
        q = q_of(b, mu); v = [q[a] for a in S if q[a] is not None]
        if not v or any(q[ch[i][n]] is None for n in NAMES): continue
        E.append(ep[i])
        for n in NAMES: Rg[n].append(max(v) - q[ch[i][n]])
    return {n: np.asarray(Rg[n], float) for n in NAMES}, np.asarray(E)
def p_last(Rg, E, who="reactive", B=5000, seed=0):
    if len(E) == 0: return float("nan")
    ue = np.unique(E); idx = [np.flatnonzero(E == e) for e in ue]; rng = np.random.default_rng(seed)
    M = np.stack([Rg[n] for n in NAMES]); k = NAMES.index(who); c = 0
    for _ in range(B):
        sel = np.concatenate([idx[p] for p in rng.integers(0, len(ue), len(ue))]); mb = M[:, sel].mean(axis=1)
        c += all(mb[k] > mb[j] for j in range(len(NAMES)) if j != k)
    return c / B
A4, B4, A3, B3 = load("exp_a_op4.json"), load("exp_b_op4_native.json"), load("exp_a_op3b.json"), load("exp_b_op3b_native.json")
import fresh_choices; print("fresh reactive choices applied:", fresh_choices.apply(A4), fresh_choices.apply(A3))
rows = []
for size in (7, 6, 5, 4):
    for S in itertools.combinations(PR, size):
        S = list(S); r = {"size": size, "subset": S}
        r["spread_op3b_2s"], _ = spread(A3["base"], S); r["spread_op3b_native"], _ = spread(B3["base"], S)
        r["spread_op4_2s"], _ = spread(A4["base"], S); r["spread_op4_native"], _ = spread(B4["base"], S)
        R2, E2 = regret(A4, A4["base"], S); R5, E5 = regret(A4, B4["base"], S)
        r["n_ret_2s"], r["n_ret_native"] = int(len(E2)), int(len(E5))
        r["mean_2s"] = {n: float(R2[n].mean()) if len(E2) else None for n in NAMES}
        r["mean_native"] = {n: float(R5[n].mean()) if len(E5) else None for n in NAMES}
        r["p_last_2s"], r["p_last_native"] = p_last(R2, E2), p_last(R5, E5)
        rows.append(r); print(size, S, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k.startswith(("spread", "n_ret", "p_last"))}, flush=True)
# planner choice usage
use = {n: np.bincount([b["choices"][n] for b in A4["base"] if not b.get("skipped")], minlength=7).tolist() for n in NAMES}
use3 = {n: np.bincount([b["choices"][n] for b in A3["base"] if not b.get("skipped")], minlength=7).tolist() for n in NAMES}
out = {"registered": "2026-11-20", "rows": rows, "choice_usage_op4": use, "choice_usage_op3b": use3}
json.dump(out, open(os.path.join(R, "c3_bank_subset_audit.json"), "w"), indent=1)
L = []
def rng_(key, size): v = [r[key] for r in rows if r["size"] == size and r[key] == r[key]]; return (min(v), max(v)) if v else (None, None)
for size in (6, 5, 4):
    L.append(f"size {size}: OP3b native spread {rng_('spread_op3b_native', size)}, OP3b 2-s {rng_('spread_op3b_2s', size)}, OP4 native {rng_('spread_op4_native', size)}, OP4 2-s {rng_('spread_op4_2s', size)}")
    L.append(f"         OP4 P(reactive last) 2-s {rng_('p_last_2s', size)} native {rng_('p_last_native', size)}; retained n 2-s {rng_('n_ret_2s', size)} native {rng_('n_ret_native', size)}")
s6 = [r for r in rows if r["size"] == 6]
R1 = all((r["n_ret_2s"] < 100 or r["n_ret_native"] < 100) or (r["p_last_2s"] < 0.10 and r["p_last_native"] > 0.50) for r in s6)
R2 = all(r["spread_op3b_native"] < 0.20 for r in rows if r["size"] in (6, 5))
R3 = all(r["spread_op4_native"] > 0.20 for r in rows if r["size"] < 7)
L += [f"R1 hold reversal bank-robust (size-6, >=100 retained): {R1}", f"R2 OP3b native < 0.20 for all size-6/5: {R2}", f"R3 OP4 native > 0.20 for all subsets: {R3}", f"choice usage OP4 {use}", f"choice usage OP3b {use3}"]
open(os.path.join(R, "c3_bank_subset_audit.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
