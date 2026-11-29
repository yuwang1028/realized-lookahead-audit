"""Statistics helpers: bootstrap CIs and paired permutation tests."""
from __future__ import annotations

import numpy as np


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_permutation_test(
    a: np.ndarray, b: np.ndarray, n_perm: int = 10000, seed: int = 0
) -> float:
    """Two-sided p-value for mean(a - b) != 0 on paired samples (same seeds)."""
    assert len(a) == len(b)
    rng = np.random.default_rng(seed)
    diff = a - b
    observed = abs(diff.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    null = np.abs((signs * diff).mean(axis=1))
    return float((null >= observed).mean())
