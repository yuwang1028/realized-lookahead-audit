"""Experiment tracker: an append-only JSONL log of every closed-loop eval,
plus a progress chart against the 80% success gate.

Every eval that matters gets logged with enough context to reproduce it
(controller, checkpoint provenance, data recipe, replan interval, episodes).
The chart answers the only question that matters day to day: are the WM
controllers converging on the gate, and what did each intervention buy?

Usage:
    from drwm.exp_tracker import log_result, plot_progress
    log_result("dagger2-radius", "wm_dr", summary, note="radius feature + eps 0.2")
    plot_progress()  # -> results/progress.png
"""
from __future__ import annotations

import json
import os
import time

LOG_PATH = "results/experiments.jsonl"
GATE = 0.80


def log_result(
    milestone: str,
    controller: str,
    summary: dict,
    note: str = "",
    replan_interval: int = 1,
    path: str = LOG_PATH,
) -> None:
    """Append one eval result. `summary` is eval.run_episodes() output."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    row = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "milestone": milestone,
        "controller": controller,
        "replan_interval": replan_interval,
        "n": summary["n"],
        "success": summary["success"]["mean"],
        "success_ci": summary["success"]["ci95"],
        "collision": summary["collision"]["mean"],
        "timeout": summary["timeout"]["mean"],
        "time": summary["time"]["mean"],
        "decide_ms": summary["decide_ms_per_step"]["mean"],
        "note": note,
    }
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def load_log(path: str = LOG_PATH) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def plot_progress(path: str = LOG_PATH, out: str = "results/progress.png",
                  replan_interval: int = 1) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in load_log(path) if r["replan_interval"] == replan_interval]
    if not rows:
        raise SystemExit("no logged results")

    milestones, seen = [], set()
    for r in rows:
        if r["milestone"] not in seen:
            milestones.append(r["milestone"])
            seen.add(r["milestone"])
    controllers, cseen = [], set()
    for r in rows:
        if r["controller"] not in cseen:
            controllers.append(r["controller"])
            cseen.add(r["controller"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    x = {m: i for i, m in enumerate(milestones)}
    for ctrl in controllers:
        pts = {}
        for r in rows:
            if r["controller"] == ctrl:
                pts[x[r["milestone"]]] = r  # last result per milestone wins
        xs = sorted(pts)
        style = dict(marker="o", lw=2)
        if not ctrl.startswith("wm_"):
            style.update(ls="--", lw=1.2, alpha=0.7)
        for ax, key in zip(axes, ("success", "collision")):
            ys = [pts[i][key] for i in xs]
            ax.plot(xs, ys, label=ctrl, **style)
            if key == "success":
                lo = [pts[i]["success_ci"][0] for i in xs]
                hi = [pts[i]["success_ci"][1] for i in xs]
                ax.fill_between(xs, lo, hi, alpha=0.12)
    axes[0].axhline(GATE, color="#d62828", ls=":", lw=2)
    axes[0].text(0.02, GATE + 0.015, "80% gate", color="#d62828", fontsize=9)
    for ax, title in zip(axes, ("Task success", "Collision rate")):
        ax.set_xticks(range(len(milestones)))
        ax.set_xticklabels(milestones, rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0, 1.02)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out
