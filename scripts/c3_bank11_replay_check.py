"""Compare the C3-B execution-order replay against the formal branch records (registered 2026-11-20).
Criteria: (a) every replayed outcome equals the formal record exactly in both orders; (b) choices equal;
(c) continuation action sequences identical between the two orders. Usage: python scripts/c3_bank11_replay_check.py"""
import json, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "isaac", "results")
KEYS = ("collided", "success", "steps", "min_margin", "progress")
tot = {"branches": 0, "outcome_mismatch": 0, "choice_mismatch": 0, "action_mismatch": 0}
lines = []
for opn, fr, ff in (("OP4", "c3_bank11_replay_op4.json", "c3_bank11_op4.json"), ("OP3b", "c3_bank11_replay_op3b.json", "c3_bank11_op3b.json")):
    pr, pf = os.path.join(R, fr), os.path.join(R, ff)
    if not os.path.exists(pr):
        lines.append(f"{opn}: replay file missing"); continue
    rep = json.load(open(pr)); formal = {b["state_idx"]: b for b in json.load(open(pf))["base"]}
    for s in rep["states"]:
        f = formal[s["state_idx"]]; runs = s["runs"]
        n = om = cm = am = 0
        for oname, run in runs.items():
            if run["choices"] != f["choices"]:
                cm += 1; lines.append(f"  {opn} state {s['state_idx']} {oname}: choices {run['choices']} != formal {f['choices']}")
            for key, br in run["branches"].items():
                h, m, a = key.split("/"); fo = f["outcomes"][h][m][a]; n += 1
                if any(br["outcome"].get(k) != fo.get(k) for k in KEYS):
                    om += 1; lines.append(f"  {opn} state {s['state_idx']} {oname} {key}: {br['outcome']} != formal {fo}")
        if len(runs) == 2:
            r1, r2 = runs.values()
            for key in r1["branches"]:
                if r1["branches"][key]["actions"] != r2["branches"][key]["actions"]:
                    am += 1; lines.append(f"  {opn} state {s['state_idx']} {key}: action sequences differ between orders")
        lines.append(f"{opn} state {s['state_idx']} (ep{s['ep']} t{s['step']}): {n} replayed branches, outcome mismatches {om}, choice mismatches {cm}, action-sequence mismatches {am}")
        tot["branches"] += n; tot["outcome_mismatch"] += om; tot["choice_mismatch"] += cm; tot["action_mismatch"] += am
verdict = "PASS" if tot["branches"] and not (tot["outcome_mismatch"] or tot["choice_mismatch"] or tot["action_mismatch"]) else "FAIL"
lines.append(f"TOTAL {tot} -> {verdict}")
txt = "\n".join(lines); print(txt); open(os.path.join(R, "c3_bank11_replay_check.txt"), "w").write(txt + "\n")
