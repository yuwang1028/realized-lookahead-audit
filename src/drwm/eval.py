"""Closed-loop evaluation with a compute-budget throttle.

`replan_interval` is the budget knob: the controller is queried only every
k-th step and its action is held in between — exactly what a slow model on a
small chip experiences. The budget sweep runs the same controllers across
replan intervals and produces the paper's core Success-vs-Budget curves.
"""
from __future__ import annotations

import time

import numpy as np

from .envs.env import DynamicNavEnv, EnvConfig, REOBSERVE
from .state import ObstacleTracker, build_state
from .metrics import bootstrap_ci


def run_episodes(
    controller,
    n_episodes: int = 100,
    replan_interval: int = 1,
    env_cfg: EnvConfig | None = None,
    seed: int = 1_000_000,
    needs_obs: bool = False,
    history_k: int = 0,
    verbose: bool = False,
) -> dict:
    env = DynamicNavEnv(env_cfg or EnvConfig(), seed=seed)
    rows = []
    for ep in range(n_episodes):
        obs = env.reset(seed=seed + ep)
        if hasattr(controller, "attach_env"):  # privileged oracle baselines
            controller.attach_env(env)
        tracker = ObstacleTracker(dt=env.cfg.dt)
        tracker.update(obs["detections"])
        done, step, action = False, 0, 4
        history = [4] * history_k
        n_reobserve = 0
        path_len, decide_time = 0.0, 0.0
        prev_xy = env.pose[:2].copy()
        while not done:
            if step % replan_interval == 0:
                state = build_state(obs, tracker, history if history_k else None)
                t0 = time.perf_counter()
                action = controller.act(state, obs) if needs_obs else controller.act(state)
                decide_time += time.perf_counter() - t0
            if action == REOBSERVE:
                n_reobserve += 1
            obs, _r, done, info = env.step(action)
            if history_k:
                history = [action] + history[:-1]
            tracker.update(obs["detections"],
                           substeps=env.cfg.reobserve_substeps if action == REOBSERVE else 1)
            path_len += float(np.linalg.norm(env.pose[:2] - prev_xy))
            prev_xy = env.pose[:2].copy()
            step += 1
        rows.append({
            "success": float(info["success"]),
            "collision": float(info["collision"]),
            "timeout": float(info["timeout"]),
            "time": info["time"],
            "path_len": path_len,
            "battery_used": 1.0 - info["battery"],
            "decide_ms_per_step": 1000.0 * decide_time / max(step, 1),
            "reobserves": float(n_reobserve),
            "sense_time_frac": n_reobserve * env.cfg.reobserve_substeps
                               * env.cfg.dt / max(info["time"], 1e-6),
        })
        if verbose and (ep + 1) % 20 == 0:
            sr = np.mean([r["success"] for r in rows])
            print(f"  {ep + 1}/{n_episodes}  running success={sr:.2f}")
    return summarize(rows)


def summarize(rows: list[dict]) -> dict:
    out = {"n": len(rows), "episodes": rows}
    for key in ("success", "collision", "timeout", "time", "path_len",
                "battery_used", "decide_ms_per_step", "reobserves",
                "sense_time_frac"):
        vals = np.array([r[key] for r in rows])
        lo, hi = bootstrap_ci(vals)
        out[key] = {"mean": float(vals.mean()), "ci95": [lo, hi]}
    return out


def print_summary(name: str, s: dict) -> None:
    m = lambda k: s[k]["mean"]
    ci = lambda k: s[k]["ci95"]
    print(
        f"{name:24s} success={m('success'):.3f} [{ci('success')[0]:.3f},{ci('success')[1]:.3f}]"
        f"  collision={m('collision'):.3f}  timeout={m('timeout'):.3f}"
        f"  time={m('time'):.1f}s  decide={m('decide_ms_per_step'):.2f}ms/step"
    )
