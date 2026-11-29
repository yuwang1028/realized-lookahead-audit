"""L2 history-sufficiency ablation — the causal test of the delay boundary.

Hypothesis chain: hidden actuation delay breaks the Markov assumption ->
WM collapses (L2 result) -> exposing the issued-command history restores it.
Sharp prediction: recovery saturates exactly at k = delay queue length, and
the saturation point MOVES when the delay does.

Grid: delay=1 with k in {0,1,2}; delay=3 with k in {0,1,3,5}.
Each cell: mini-pipeline (600 base eps -> train state variant -> 1 DAgger
round -> eval at 10 Hz and 2 Hz), single seed first.

Usage: python scripts/l2_history_ablation.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from drwm.controller import ControllerConfig, WMController
from drwm.data import collect, merge
from drwm.envs.env import make_level_cfg
from drwm.eval import print_summary, run_episodes
from drwm.exp_tracker import log_result
from drwm.train import save_checkpoint, train_wm

GRID = [(1, 0), (1, 1), (1, 2), (3, 0), (3, 1), (3, 3), (3, 5)]
SEED = 0
CCFG = ControllerConfig(horizon=15)


def cell(delay: int, k: int):
    tag = f"hist-d{delay}-k{k}"
    print(f"=== {tag} ===", flush=True)
    cfg = make_level_cfg("L2", actuation_delay=delay)

    base = collect(600, seed=SEED, epsilon=0.05, random_ep_frac=0.10,
                   env_cfg=cfg, history_k=k, verbose=False)
    m, _ = train_wm("state", base, epochs=20, horizon=15, seed=SEED,
                    pos_weight_override=50.0, verbose=False)

    on_policy = collect(150, seed=SEED + 5000, epsilon=0.20, random_ep_frac=0.0,
                        env_cfg=cfg, policy=WMController(m, CCFG),
                        history_k=k, verbose=False)
    agg = merge([base, on_policy])
    m, h = train_wm("state", agg, epochs=20, horizon=15, seed=SEED,
                    pos_weight_override=50.0, verbose=False)
    save_checkpoint(m, f"ckpt/{tag}.pt", extra={"history": h})

    for interval in (1, 5):
        s = run_episodes(WMController(m, CCFG), n_episodes=100,
                         replan_interval=interval, env_cfg=cfg, history_k=k)
        log_result(tag, "wm_state", s, replan_interval=interval)
        print_summary(f"{tag}@{interval}", s)


if __name__ == "__main__":
    for delay, k in GRID:
        cell(delay, k)
    print("=== ablation done ===")
