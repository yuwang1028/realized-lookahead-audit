"""Trajectory collection and the windowed dataset for multi-step WM training.

Collection policy is a mixture of the reactive controller and random actions,
so the data contains both competent behavior and collisions (the risk head
needs positive labels).
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .baselines import ReactiveController
from .envs.env import DynamicNavEnv, EnvConfig, N_ACTIONS, REOBSERVE
from .state import ObstacleTracker, build_state, VEC_DIM, GRID_DIM


def collect(
    n_episodes: int,
    seed: int = 0,
    epsilon: float = 0.25,
    random_ep_frac: float = 0.15,
    env_cfg: EnvConfig | None = None,
    policy=None,
    history_k: int = 0,
    verbose: bool = True,
) -> dict:
    """Exploration must be temporally extended: the controller will query the
    model with HELD action sequences ('forward for 1s'), so the data must
    contain held random actions driving into obstacles — single-step epsilon
    noise gets corrected by the next reactive action and produces almost no
    action-conditional collision signal (learned risk stays blind)."""
    env = DynamicNavEnv(env_cfg or EnvConfig(), seed=seed)
    policy = policy or ReactiveController()
    rng = np.random.default_rng(seed)

    vecs, grids, acts, colls, goal_dists, goal_dists_pre, ep_ids = [], [], [], [], [], [], []
    stats = {"success": 0, "collision": 0, "timeout": 0}

    for ep in range(n_episodes):
        obs = env.reset(seed=seed * 100_000 + ep)
        tracker = ObstacleTracker(dt=env.cfg.dt)
        tracker.update(obs["detections"])
        pure_random = rng.random() < random_ep_frac
        held_action, hold_left = 0, 0
        history = [4] * history_k  # most recent first; init "stopped"
        done = False
        while not done:
            state = build_state(obs, tracker, history if history_k else None)
            if hold_left > 0:
                a = held_action
                hold_left -= 1
            elif pure_random or rng.random() < epsilon:
                held_action = int(rng.integers(N_ACTIONS))
                hold_left = int(rng.integers(3, 11))
                a = held_action
            else:
                try:
                    a = policy.act(state, obs)
                except TypeError:
                    a = policy.act(state)
            d_pre = env._prev_goal_dist  # true path-distance at the pre-action state
            obs, _r, done, info = env.step(a)
            if history_k:
                history = [a] + history[:-1]
            tracker.update(obs["detections"],
                           substeps=env.cfg.reobserve_substeps if a == REOBSERVE else 1)
            vecs.append(state["vec"])
            grids.append(state["grid"])
            acts.append(a)
            colls.append(float(info["collision"]))
            goal_dists_pre.append(d_pre)
            goal_dists.append(info["goal_dist"])
            ep_ids.append(ep)
        for k in stats:
            stats[k] += int(info[k])
        if verbose and (ep + 1) % 50 == 0:
            print(f"  collected {ep + 1}/{n_episodes} episodes  {stats}")

    data = {
        "vec": np.asarray(vecs, dtype=np.float32),
        "grid": np.asarray(grids, dtype=np.float32),
        "action": np.asarray(acts, dtype=np.int64),
        "collision": np.asarray(colls, dtype=np.float32),
        "goal_dist": np.asarray(goal_dists, dtype=np.float32),
        "goal_dist_pre": np.asarray(goal_dists_pre, dtype=np.float32),
        "episode": np.asarray(ep_ids, dtype=np.int64),
    }
    if verbose:
        print(f"total steps: {len(data['vec'])}  outcome mix: {stats}")
    return data


class WindowDataset(Dataset):
    """Rollout windows with absorbing-state padding at episode ends.

    Step k = 1..H corresponds to transition j = t+k-1. Targets:
      collision : collision at any transition t..j (cumulative)
      progress  : goal_dist_pre[t] - goal_dist_post[j]
      state     : vec at row j+1 (the state after k actions)
      grid      : grid at row j+1

    Windows may extend past the episode end: indices are clipped to the
    terminal row, so a crash at step 3 of 10 stays supervised (collision
    absorbs to 1, state/progress freeze). Requiring the full horizon inside
    the episode silently discards ~90% of collision supervision — every
    crash would contribute exactly one positive window.
    """

    def __init__(self, data: dict, horizon: int = 10):
        self.d = data
        self.h = horizon
        ep = data["episode"]
        n = len(ep)
        bounds = np.r_[np.where(np.diff(ep) != 0)[0], n - 1]
        self.last = np.empty(n, dtype=np.int64)
        s = 0
        for e_end in bounds:
            self.last[s: e_end + 1] = e_end
            s = e_end + 1
        # Any row with at least one transition after it can start a window.
        self.starts = np.arange(n)[self.last - np.arange(n) >= 1]

    def attach_geo(self, n_seqs: int = 2, seed: int = 0, verbose: bool = True) -> None:
        """Precompute MPC-distillation labels: for each window, sample random
        two-phase action sequences and label per-step risk with the geometric
        scorer (running-min clearance mapped through the MPC risk ramp).

        This is the counterfactual supervision real rollouts cannot provide
        at scale: dense risk labels for arbitrary action sequences from every
        state, no crashes required."""
        import time as _time
        from .controller import GeometricScorer

        scorer = GeometricScorer()
        # Ramp calibrated to true collision geometry (robot radius 0.30):
        # geo risk 1.0 only when the rollout actually intersects an obstacle.
        hard, soft = 0.30, 0.50
        rng = np.random.default_rng(seed)
        h, n = self.h, len(self.starts)
        prims = np.array([0, 1, 2, 3, 4, 5, 6])
        a1 = rng.choice(prims, size=(n, n_seqs))
        a2 = rng.choice(prims, size=(n, n_seqs))
        self.geo_actions = np.repeat(a1[:, :, None], h, axis=2)
        self.geo_actions[:, :, h // 2:] = np.repeat(
            a2[:, :, None], h - h // 2, axis=2
        )
        self.geo_risk = np.zeros((n, n_seqs, h), dtype=np.float32)
        t0 = _time.time()
        traj_cache: dict[tuple, np.ndarray] = {}
        for i, start in enumerate(self.starts):
            state = {"vec": self.d["vec"][start], "grid": self.d["grid"][start]}
            for g in range(n_seqs):
                key = (int(a1[i, g]), int(a2[i, g]))
                traj = traj_cache.get(key)
                if traj is None:
                    traj = scorer.rollout_pose(self.geo_actions[i, g])
                    traj_cache[key] = traj
                clear = scorer.clearance_profile(traj, state)
                self.geo_risk[i, g] = np.clip((soft - clear) / (soft - hard), 0.0, 1.0)
            if verbose and (i + 1) % 50000 == 0:
                print(f"  geo labels {i + 1}/{n} ({_time.time() - t0:.0f}s)")
        self.geo_actions = self.geo_actions.astype(np.int64)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, i: int) -> dict:
        t = int(self.starts[i])
        last = int(self.last[t])
        ks = np.arange(1, self.h + 1)
        j = np.minimum(t + ks - 1, last)      # transition indices (absorbing)
        jn = np.minimum(t + ks, last)         # next-state row indices (absorbing)

        cum = np.maximum.accumulate(self.d["collision"][t: last + 1])
        coll = cum[j - t]
        item = {
            "vec": torch.from_numpy(self.d["vec"][t]),
            "grid": torch.from_numpy(self.d["grid"][t]),
            "actions": torch.from_numpy(self.d["action"][j].copy()),
            "collision": torch.from_numpy(coll.astype(np.float32)),
            "progress": torch.from_numpy(
                (self.d["goal_dist_pre"][t] - self.d["goal_dist"][j]).copy()
            ),
            "state_tgt": torch.from_numpy(self.d["vec"][jn].copy()),
            "grid_tgt": torch.from_numpy(self.d["grid"][jn].copy()),
        }
        if hasattr(self, "geo_risk"):
            item["geo_actions"] = torch.from_numpy(self.geo_actions[i])
            item["geo_risk"] = torch.from_numpy(self.geo_risk[i])
        if "intervene" in self.d:
            item["intervene"] = torch.tensor(
                float(self.d["intervene"][t]), dtype=torch.float32)
        if "q_values" in self.d:
            item["q_values"] = torch.from_numpy(self.d["q_values"][t].copy())
        return item


def merge(datasets: list[dict]) -> dict:
    """Concatenate datasets, offsetting episode ids so windows never span
    two source episodes."""
    out, offset = {}, 0
    eps = []
    for d in datasets:
        eps.append(d["episode"] + offset)
        offset = int(eps[-1].max()) + 1
    # Optional labels (e.g. intervene) may be present in only some sources;
    # default them to zeros where absent so the union stays concatenable.
    optional = {"intervene", "q_actions", "q_values"}
    keys = [k for k in datasets[0] if k not in optional]
    for k in keys:
        out[k] = np.concatenate(eps) if k == "episode" else \
            np.concatenate([d[k] for d in datasets])
    for k in optional:
        if any(k in d for d in datasets):
            fill_nan = (k == "q_values")
            parts = []
            for d in datasets:
                if k in d:
                    parts.append(d[k])
                else:
                    shape = (len(d["vec"]), 7) if k in ("q_actions", "q_values") \
                        else (len(d["vec"]),)
                    fill = np.full(shape, np.nan if fill_nan else 0.0,
                                   dtype=np.float32)
                    parts.append(fill)
            out[k] = np.concatenate(parts)
    return out


def save(data: dict, path: str) -> None:
    np.savez_compressed(path, **data)


def load(path: str) -> dict:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}
