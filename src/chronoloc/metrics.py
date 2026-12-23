"""Evaluation measures (Section 4.5)."""
from __future__ import annotations

from typing import Callable, Dict, Hashable, Sequence

import numpy as np


def median_abs_error(estimate, truth) -> float:
    return float(np.median(np.abs(np.asarray(estimate, dtype=float) - np.asarray(truth, dtype=float))))


def share_both(t_est, t_true, x_est, x_true, t_limit: float = 60.0, x_limit: float = 100.0) -> float:
    """Share of crashes within both limits of the verified point."""
    ok = (np.abs(np.asarray(t_est, float) - np.asarray(t_true, float)) <= t_limit) & (
        np.abs(np.asarray(x_est, float) - np.asarray(x_true, float)) <= x_limit)
    return float(np.mean(ok))


def share_large(estimate, truth, limit: float = 300.0) -> float:
    """Share of large errors, those above ``limit``."""
    return float(np.mean(np.abs(np.asarray(estimate, dtype=float) - np.asarray(truth, dtype=float)) > limit))


def coverage(lower, upper, truth) -> float:
    """Share of intervals that contain the verified value."""
    truth = np.asarray(truth, dtype=float)
    return float(np.mean((np.asarray(lower, float) <= truth) & (truth <= np.asarray(upper, float))))


def median_half_width(lower, upper) -> float:
    return float(np.median(0.5 * (np.asarray(upper, float) - np.asarray(lower, float))))


def recovered_share(not_recovered_t, not_recovered_x) -> Dict[str, float]:
    zt, zx = np.asarray(not_recovered_t), np.asarray(not_recovered_x)
    return {"time": float(np.mean(zt == 0)), "position": float(np.mean(zx == 0)),
            "both": float(np.mean((zt == 0) & (zx == 0)))}


def calibrated_share(not_recovered_t, not_recovered_x, half_t, half_x, precision_t: float, precision_x: float) -> float:
    """Share of all crashes that are recovered and whose calibrated half-widths stay within the required precision."""
    ok = ((np.asarray(not_recovered_t) == 0) & (np.asarray(not_recovered_x) == 0)
          & (np.asarray(half_t, float) <= precision_t) & (np.asarray(half_x, float) <= precision_x))
    return float(np.mean(ok))


def cluster_bootstrap(statistic: Callable[[np.ndarray], float], clusters: Sequence[Hashable], n_boot: int = 2000,
                      level: float = 0.95, seed: int = 0):
    """Percentile interval of ``statistic`` from a bootstrap that resamples clusters.

    ``statistic`` receives the indices of the resampled cases. With route-days as clusters, the draws of a crash
    stay together. Returns the estimate on all cases and the two bounds.
    """
    clusters = np.array([str(c) for c in clusters])
    ids, inverse = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inverse == j) for j in range(ids.size)]
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, ids.size, ids.size)
        draws[b] = statistic(np.concatenate([members[j] for j in pick]))
    lo, hi = np.nanpercentile(draws, [50 * (1 - level), 100 - 50 * (1 - level)])
    return float(statistic(np.arange(clusters.size))), float(lo), float(hi)


def median_difference(error_a, error_b, clusters, n_boot: int = 2000, level: float = 0.95, seed: int = 0):
    """Difference of two median absolute errors, a minus b, with its cluster bootstrap interval."""
    a, b = np.abs(np.asarray(error_a, dtype=float)), np.abs(np.asarray(error_b, dtype=float))
    return cluster_bootstrap(lambda idx: float(np.median(a[idx]) - np.median(b[idx])), clusters, n_boot, level, seed)


def holm(p_values: Sequence[float], alpha: float = 0.05) -> np.ndarray:
    """Holm correction within one family: which hypotheses are rejected."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    reject = np.zeros(p.size, dtype=bool)
    for rank, i in enumerate(order):
        if p[i] > alpha / (p.size - rank):
            break
        reject[i] = True
    return reject


def bootstrap_p_value(error_a, error_b, clusters, n_boot: int = 2000, seed: int = 0) -> float:
    """Two-sided bootstrap p value of the difference of two median absolute errors.

    Twice the smaller of the shares of resampled differences at or below zero and at or above zero, with one
    resample added to numerator and denominator.
    """
    a, b = np.abs(np.asarray(error_a, dtype=float)), np.abs(np.asarray(error_b, dtype=float))
    clusters = np.asarray(clusters)
    ids, inverse = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inverse == j) for j in range(ids.size)]
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for r in range(n_boot):
        idx = np.concatenate([members[j] for j in rng.integers(0, ids.size, ids.size)])
        draws[r] = np.median(a[idx]) - np.median(b[idx])
    tail = min(np.sum(draws <= 0), np.sum(draws >= 0))
    return float(min(1.0, 2.0 * (tail + 1) / (n_boot + 1)))


def summary(t_est, x_est, t_true, x_true) -> Dict[str, float]:
    """Accuracy measures of one method on one set of crashes."""
    return {
        "time_error_s": median_abs_error(t_est, t_true),
        "position_error_m": median_abs_error(x_est, x_true),
        "both_share": share_both(t_est, t_true, x_est, x_true),
        "large_time_error_share": share_large(t_est, t_true),
    }
