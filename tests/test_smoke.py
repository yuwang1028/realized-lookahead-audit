import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from drwm.baselines import ReactiveController
from drwm.controller import MPCController, WMController
from drwm.data import WindowDataset, collect
from drwm.envs.env import DynamicNavEnv, EnvConfig, N_ACTIONS
from drwm.models.wm import VARIANTS, make_model
from drwm.state import GRID_DIM, VEC_DIM, ObstacleTracker, build_state
from drwm.train import train_wm


def test_env_random_rollout():
    for layout in ("corridor", "blind_corner", "warehouse"):
        env = DynamicNavEnv(EnvConfig(layout=layout), seed=0)
        obs = env.reset(seed=1)
        rng = np.random.default_rng(0)
        for _ in range(300):
            obs, r, done, info = env.step(int(rng.integers(N_ACTIONS)))
            assert np.isfinite(obs["scan"]).all()
            if done:
                break
        assert info["collision"] or info["success"] or info["timeout"] or not done


def test_state_shapes():
    env = DynamicNavEnv(EnvConfig(layout="corridor"), seed=0)
    obs = env.reset(seed=2)
    tracker = ObstacleTracker()
    tracker.update(obs["detections"])
    s = build_state(obs, tracker)
    assert s["vec"].shape == (VEC_DIM,)
    assert s["grid"].shape == (GRID_DIM,)
    assert np.isfinite(s["vec"]).all()


def test_models_forward_and_params():
    counts = {}
    for v in VARIANTS:
        m = make_model(v)
        h = m.encode(torch.zeros(2, VEC_DIM), torch.zeros(2, GRID_DIM))
        out = m.rollout(h, torch.zeros(2, 5, dtype=torch.long))
        assert out["risk"].shape == (2, 5)
        assert out["prog_mu"].shape == (2, 5)
        counts[v] = m.count_params()
    assert counts["full"] > counts["state"] > counts["dr"]


def test_train_and_control_smoke():
    data = collect(6, seed=3, verbose=False)
    ds = WindowDataset(data, horizon=5)
    assert len(ds) > 50
    model, _ = train_wm("dr", data, horizon=5, epochs=1, batch_size=64, verbose=False)
    env = DynamicNavEnv(EnvConfig(layout="corridor"), seed=0)
    obs = env.reset(seed=4)
    tracker = ObstacleTracker()
    tracker.update(obs["detections"])
    s = build_state(obs, tracker)
    for ctrl in (WMController(model), MPCController()):
        a = ctrl.act(s)
        assert 0 <= a < N_ACTIONS
    a = ReactiveController().act(s, obs)
    assert 0 <= a < N_ACTIONS
