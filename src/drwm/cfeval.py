"""Counterfactual evaluation: the metric offline validation loss cannot give.

The controller queries the model with (state, candidate-sequence) pairs the
behavior distribution never contained. In simulation we can score those
queries against ground truth exactly: snapshot the env, actually execute the
candidate sequence, record whether it collides. counterfactual_auc() is the
resulting AUC of the model's risk head on those true counterfactual outcomes.

The paper figure this feeds: x = offline metric (val loss / AUC on logged
trajectories), y = closed-loop success, one point per training seed — with
counterfactual AUC explaining the closed-loop spread that offline metrics
cannot.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from .baselines import ReactiveController
from .envs.env import DynamicNavEnv, EnvConfig
from .state import ObstacleTracker, build_state


def _rollout_ground_truth(env: DynamicNavEnv, seq: np.ndarray) -> float:
    """Execute an action sequence on a deep-copied env; 1.0 if it collides."""
    sim = copy.deepcopy(env)
    for a in seq:
        _obs, _r, done, info = sim.step(int(a))
        if done:
            return float(info["collision"])
    return 0.0


def _rollout_value(env: DynamicNavEnv, seq: np.ndarray, lambda_risk: float) -> float:
    """True value of a candidate: path progress minus collision penalty."""
    sim = copy.deepcopy(env)
    d0 = sim._prev_goal_dist
    for a in seq:
        _obs, _r, done, info = sim.step(int(a))
        if done and info["collision"]:
            return (d0 - info["goal_dist"]) - lambda_risk
        if done:
            break
    return d0 - sim._prev_goal_dist


@torch.no_grad()
def counterfactual_auc(
    model,
    n_states: int = 150,
    n_seqs: int = 8,
    horizon: int = 10,
    env_cfg: EnvConfig | None = None,
    seed: int = 5_000_000,
    state_stride: int = 15,
) -> dict:
    """AUC of the risk head on true counterfactual outcomes.

    States are visited by the reactive policy (a fixed, model-independent
    state distribution so every checkpoint is scored on identical queries);
    candidate sequences are random two-phase holds, the controller's query
    family.
    """
    env = DynamicNavEnv(env_cfg or EnvConfig(), seed=seed)
    policy = ReactiveController()
    rng = np.random.default_rng(seed)
    prims = np.array([0, 1, 2, 3, 4, 5, 6])

    preds, labels = [], []
    ep = 0
    while len(preds) < n_states * n_seqs:
        obs = env.reset(seed=seed + ep)
        tracker = ObstacleTracker(dt=env.cfg.dt)
        tracker.update(obs["detections"])
        done, step = False, 0
        while not done:
            state = build_state(obs, tracker)
            if step % state_stride == 0 and len(preds) < n_states * n_seqs:
                h0 = model.encode(
                    torch.tensor(state["vec"]).unsqueeze(0),
                    torch.tensor(state["grid"]).unsqueeze(0),
                )
                for _ in range(n_seqs):
                    a1, a2 = rng.choice(prims, 2)
                    seq = np.array([a1] * (horizon // 2) + [a2] * (horizon - horizon // 2))
                    labels.append(_rollout_ground_truth(env, seq))
                    out = model.rollout(
                        h0, torch.tensor(seq).unsqueeze(0), decode=False
                    )
                    preds.append(float(torch.sigmoid(out["risk"]).max()))
            a = policy.act(state, obs)
            obs, _r, done, _info = env.step(a)
            tracker.update(obs["detections"])
            step += 1
        ep += 1

    preds, labels = np.array(preds), np.array(labels)
    pos, neg = preds[labels > 0.5], preds[labels < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return {"auc": float("nan"), "n": len(preds), "pos_frac": float(labels.mean())}
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return {
        "auc": float(gt / (len(pos) * len(neg))),
        "n": len(preds),
        "pos_frac": float(labels.mean()),
        "risk_at_pos": float(pos.mean()),
        "risk_at_neg": float(neg.mean()),
    }


@torch.no_grad()
def decision_regret(
    model,
    n_states: int = 120,
    horizon: int = 10,
    lambda_risk: float = 4.0,
    env_cfg: EnvConfig | None = None,
    seed: int = 6_000_000,
    state_stride: int = 20,
) -> dict:
    """Mean regret of the model's candidate choice vs. the oracle choice.

    At each probe state, EVERY motion candidate the controller would score is
    executed on env snapshots to get its true value V = progress -
    lambda*collision; regret = V(oracle best) - V(model's argmax). This
    measures counterfactual quality in the only currency that matters —
    ranking AUC saturates because most random sequences are trivially safe
    or trivially fatal, while closed-loop failures come from magnitude
    errors at the argmax."""
    from .controller import candidate_sequences, REOBSERVE

    seqs, _costs = candidate_sequences(horizon)
    keep = seqs[:, 0] != REOBSERVE
    seqs = seqs[keep]
    seq_t = torch.as_tensor(seqs)

    env = DynamicNavEnv(env_cfg or EnvConfig(), seed=seed)
    policy = ReactiveController()
    regrets, chosen_crash, oracle_v, critical = [], [], [], []
    ep, probed = 0, 0
    while probed < n_states:
        obs = env.reset(seed=seed + ep)
        tracker = ObstacleTracker(dt=env.cfg.dt)
        tracker.update(obs["detections"])
        done, step = False, 0
        while not done:
            state = build_state(obs, tracker)
            if step % state_stride == 0 and probed < n_states:
                v_true = np.array([
                    _rollout_value(env, s, lambda_risk) for s in seqs
                ])
                h0 = model.encode(
                    torch.tensor(state["vec"]).unsqueeze(0),
                    torch.tensor(state["grid"]).unsqueeze(0),
                )
                out = model.rollout(h0.repeat(len(seqs), 1), seq_t, decode=False)
                risk = torch.sigmoid(out["risk"]).max(dim=1).values.numpy()
                prog = out["prog_mu"][:, -1].numpy()
                pick = int(np.argmax(prog - lambda_risk * risk))
                crashing = v_true < -1.0  # collision penalty dominates value
                regrets.append(float(v_true.max() - v_true[pick]))
                chosen_crash.append(float(crashing[pick]))
                oracle_v.append(float(v_true.max()))
                # Decision-critical: a wrong pick is fatal, a right pick exists.
                critical.append(bool(crashing.mean() >= 0.15 and not crashing.all()))
                probed += 1
            a = policy.act(state, obs)
            obs, _r, done, _info = env.step(a)
            tracker.update(obs["detections"])
            step += 1
        ep += 1
    regrets = np.array(regrets)
    chosen_crash = np.array(chosen_crash)
    crit = np.array(critical)
    out = {
        "mean_regret": float(regrets.mean()),
        "p90_regret": float(np.quantile(regrets, 0.9)),
        "chosen_crash_rate": float(chosen_crash.mean()),
        "n": len(regrets),
        "critical_frac": float(crit.mean()),
    }
    if crit.any():
        out["critical_regret"] = float(regrets[crit].mean())
        out["critical_crash_pick"] = float(chosen_crash[crit].mean())
        out["n_critical"] = int(crit.sum())
    return out
