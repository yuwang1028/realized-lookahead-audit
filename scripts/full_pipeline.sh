#!/bin/zsh
# Full retrain pipeline after a state-representation change:
# base collection -> train -> 2 DAgger rounds -> closed-loop eval.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python

echo "=== [1/5] base collection (800 eps) ==="
$PY -c "
import sys; sys.path.insert(0, 'src')
from drwm.data import collect, save
d = collect(800, seed=0, epsilon=0.05, random_ep_frac=0.10, verbose=False)
save(d, 'data/train.npz')
import numpy as np
print('steps:', len(d['vec']))
"

echo "=== [2/5] initial training (15 epochs) ==="
$PY scripts/train_wm.py --data data/train.npz --variant all --epochs 15 --out ckpt

echo "=== [3/5] DAgger round 1 ==="
$PY scripts/dagger_round.py --base data/train.npz --episodes-per-variant 150 \
    --round 1 --epochs 15 --epsilon 0.20 2>&1 | grep -vE "collected [0-9]+/"

echo "=== [4/5] DAgger round 2 ==="
$PY scripts/dagger_round.py --base data/train_dagger1.npz --episodes-per-variant 150 \
    --round 2 --epochs 15 --epsilon 0.20 2>&1 | grep -vE "collected [0-9]+/"

echo "=== [5/5] closed-loop eval (interval 1) ==="
$PY -c "
import sys; sys.path.insert(0, 'src')
from drwm.baselines import ReactiveController
from drwm.controller import MPCController, WMController
from drwm.eval import run_episodes, print_summary
from drwm.train import load_checkpoint
ctrls = {'reactive': (ReactiveController(), True), 'mpc': (MPCController(), False)}
for v in ('full', 'state', 'dr'):
    ctrls[f'wm_{v}'] = (WMController(load_checkpoint(f'ckpt/wm_{v}_s0.pt')), False)
for name, (c, needs_obs) in ctrls.items():
    s = run_episodes(c, n_episodes=60, replan_interval=1, needs_obs=needs_obs)
    print_summary(name, s)
"
echo "=== pipeline done ==="
