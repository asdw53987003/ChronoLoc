"""Split conformal calibration of the intervals (Sections 3.6 and S1.5, Eqs. (25) and (S.4))."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np


def required_rank(n_crashes: int, alpha: float) -> int:
    """Rank ceil((n + 1)(1 - alpha)) of Eq. (25)."""
    return int(np.ceil((n_crashes + 1) * (1.0 - alpha) - 1e-12))


def min_group_size(alpha: float) -> int:
    """Smallest number of crashes for which the rank of Eq. (25) does not exceed it (nine at alpha = 0.1)."""
    n = 1
    while required_rank(n, alpha) > n:
        n += 1
    return n


def calibrated_level(levels: Sequence[float], crashes: Sequence[Hashable], alpha: float) -> float:
    """Calibrated level of one calibration group.

    ``levels[i]`` is the smallest level at which the interval of a calibration case contains its verified value
    (infinite if this value lies outside the search window) and ``crashes[i]`` the crash of the case. With one case
    per crash this is the ceil((n + 1)(1 - alpha))-th smallest level, Eq. (25). With several draws of a crash, its
    draws share one unit of weight, Eq. (S.4). The result is infinite, which stands for the whole window, if the
    rank exceeds the number of crashes or the selected level is infinite.
    """
    levels = np.asarray(levels, dtype=float)
    ids, inverse, counts = np.unique(np.array([str(c) for c in crashes]), return_inverse=True, return_counts=True)
    n = ids.size
    rank = required_rank(n, alpha)
    if n == 0 or rank > n:
        return float("inf")
    weight = 1.0 / counts[inverse]
    order = np.argsort(levels, kind="stable")
    cum = np.cumsum(weight[order])
    pos = int(np.searchsorted(cum, rank - 1e-9, side="left"))
    if pos >= levels.size:
        return float("inf")
    return float(levels[order][pos])


class Calibrator:
    """Calibrated levels for the groups of one test fold.

    A group is one penetration rate, one quantity and one decision. With clusters given, each group takes one crash
    drawn at random from each cluster, with all the cases (draws) of that crash. A group in which the rank of
    Eq. (25) exceeds the number of crashes, an empty group included, is merged with the group of a neighboring rate:
    the next lower rate if it has such a group, otherwise the next higher one. In the merged group the cases of one
    crash share one unit of weight, as its draws do.
    """

    def __init__(self, alpha: float, rates: Optional[Sequence[float]] = None):
        self.alpha = alpha
        self.rates = sorted(rates, reverse=True) if rates is not None else None
        self._cases: Dict[Tuple, List[Tuple[float, Hashable, Hashable]]] = defaultdict(list)
        self._kept: Dict[Tuple, List[Tuple[float, Hashable]]] = {}
        self.levels: Dict[Tuple, float] = {}
        self.merged: Dict[Tuple, Tuple] = {}

    def add(self, rate, quantity: str, not_recovered: int, level: float, crash: Hashable,
            cluster: Optional[Hashable] = None) -> None:
        self._cases[(rate, quantity, int(not_recovered))].append((float(level), crash, cluster))

    def _draw(self, cases, rng: Optional[np.random.Generator]) -> List[Tuple[float, Hashable]]:
        """One crash from each cluster of a group; every crash if no clusters were given."""
        by: Dict[Hashable, List[Hashable]] = defaultdict(list)
        for _, crash, cluster in cases:
            key = ("crash", crash) if cluster is None else ("cluster", cluster)
            if crash not in by[key]:
                by[key].append(crash)
        rng = rng if rng is not None else np.random.default_rng(0)
        keep = {key: (crashes[0] if len(crashes) == 1 else crashes[int(rng.integers(len(crashes)))])
                for key, crashes in sorted(by.items(), key=lambda kv: str(kv[0]))}
        return [(level, crash) for level, crash, cluster in cases
                if keep[("crash", crash) if cluster is None else ("cluster", cluster)] == crash]

    def fit(self, rng: Optional[np.random.Generator] = None) -> "Calibrator":
        need = min_group_size(self.alpha)
        rates = self.rates or sorted({k[0] for k in self._cases}, reverse=True)
        self._kept = {key: self._draw(cases, rng) for key, cases in sorted(self._cases.items(), key=str)}
        kinds = sorted({(k[1], k[2]) for k in self._cases})
        for rate in rates:
            for quantity, z in kinds:
                key = (rate, quantity, z)
                cases = list(self._kept.get(key, []))
                if len({c for _, c in cases}) < need and len(rates) > 1:
                    i = rates.index(rate)
                    for j in ([i + 1] if i + 1 < len(rates) else []) + ([i - 1] if i > 0 else []):
                        other = (rates[j], quantity, z)
                        if self._kept.get(other):
                            cases = cases + list(self._kept[other])  # cases of one crash share its weight
                            self.merged[key] = other
                            break
                self.levels[key] = (calibrated_level([lv for lv, _ in cases], [c for _, c in cases], self.alpha)
                                    if cases else float("inf"))
        return self

    def group_sizes(self) -> Dict[Tuple, int]:
        """Number of calibration crashes of every group after the draw and before merging."""
        return {key: len({c for _, c in cases}) for key, cases in self._kept.items()}

    def level(self, rate, quantity: str, not_recovered: int) -> float:
        """Calibrated level of a group; infinite (whole window) for a group without calibration crashes."""
        return self.levels.get((rate, quantity, int(not_recovered)), float("inf"))


def cluster_folds(cluster_ids: Sequence[Hashable], n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Fold of every crash; the crashes of a cluster stay in one fold and the folds have similar sizes."""
    ids = [str(c) for c in cluster_ids]
    unique, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(unique.size)
    order = order[np.argsort(-counts[order], kind="stable")]         # large clusters first
    size = np.zeros(n_folds, dtype=int)
    fold_of = np.zeros(unique.size, dtype=int)
    for c in order:
        f = int(np.argmin(size))
        fold_of[c] = f
        size[f] += counts[c]
    return fold_of[inverse]


def fold_roles(test_fold: int, n_folds: int = 5) -> Dict[str, List[int]]:
    """For a test fold, the next fold is the calibration set and the remaining folds are the training set."""
    cal = (test_fold + 1) % n_folds
    return {"test": [test_fold], "calibration": [cal],
            "training": [f for f in range(n_folds) if f not in (test_fold, cal)]}
