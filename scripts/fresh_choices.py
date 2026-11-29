"""Amendment A3 (2026-11-20): apply the hold-aware reactive planner's FRESH rotation direction to a
loaded Experiment A result (in memory; raw files untouched). The VFH rule rotates toward the goal side
(5 = left if sin(goal bearing) > 0 else 6 = right); the recorded choice could carry a direction
committed at the end of an earlier branch rollout. Returns the number of changed states."""


def apply(A):
    n = 0
    for b in A.get("base", []):
        if b.get("skipped"):
            continue
        c = b["choices"]
        if c.get("reactive") in (5, 6):
            fresh = 5 if b["vec"][1] > 0 else 6
            if fresh != c["reactive"]:
                c["reactive_recorded"] = c["reactive"]; c["reactive"] = fresh; n += 1
    A["fresh_reactive_applied"] = n
    return n
