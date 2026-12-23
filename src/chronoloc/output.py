"""Output module: estimates, intervals and the recoverability decision (Sections 3.6 and S1.5).

All functions work on one marginal distribution over consecutive cells, given by the cell masses and the cell edges.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .config import OutputConfig


def median(mass: np.ndarray, edges: np.ndarray) -> float:
    """Median of a distribution over cells, with the mass of a cell spread evenly over it."""
    mass = np.asarray(mass, dtype=float)
    cum = np.concatenate(([0.0], np.cumsum(mass))) / mass.sum()
    return float(np.interp(0.5, cum, edges))


def ranking(mass: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Cells by decreasing mass; cells of equal mass by their distance from the median, then earlier cells first."""
    mid = 0.5 * (edges[1:] + edges[:-1])
    dist = np.abs(mid - median(mass, edges))
    return np.lexsort((np.arange(mass.size), dist, -np.asarray(mass, dtype=float)))


def interval(mass: np.ndarray, edges: np.ndarray, level: float) -> Tuple[float, float]:
    """I(kappa) of Eq. (23): the smallest interval that holds the cells whose cumulative mass does not exceed kappa.

    The bounds are interpolated within the last selected cell of the ranking: if this cell lies at an end of the
    hull, the bound at that end moves inward from its outer edge by the share of its mass that is not needed times
    the cell width; if it is the only cell, both bounds move by half this amount.
    """
    mass = np.asarray(mass, dtype=float) / np.sum(mass)
    if level >= 1.0:
        return float(edges[0]), float(edges[-1])
    order = ranking(mass, edges)
    before = np.concatenate(([0.0], np.cumsum(mass[order])[:-1]))        # V(g) in the order of the ranking
    n_sel = max(int(np.searchsorted(before, level, side="right")), 1)
    chosen = order[:n_sel]
    last = int(chosen[-1])
    lo_cell, hi_cell = int(chosen.min()), int(chosen.max())
    lo, hi = float(edges[lo_cell]), float(edges[hi_cell + 1])
    need = 1.0 if mass[last] <= 0 else min(max((level - before[n_sel - 1]) / mass[last], 0.0), 1.0)
    spare = (1.0 - need) * (edges[last + 1] - edges[last])
    if n_sel == 1:
        return lo + 0.5 * spare, hi - 0.5 * spare
    if last == lo_cell:
        lo += spare
    elif last == hi_cell:
        hi -= spare
    return lo, hi


def level_of(mass: np.ndarray, edges: np.ndarray, value: float) -> float:
    """Smallest level at which the interval contains ``value`` (infinite outside the cells)."""
    mass = np.asarray(mass, dtype=float) / np.sum(mass)
    if not (edges[0] <= value <= edges[-1]):
        return float("inf")
    order = ranking(mass, edges)
    before = np.concatenate(([0.0], np.cumsum(mass[order])[:-1]))
    lo_cell = hi_cell = int(order[0])
    for r, cell in enumerate(order):
        cell = int(cell)
        width = edges[cell + 1] - edges[cell]
        if r == 0:
            mid = 0.5 * (edges[cell] + edges[cell + 1])
            if edges[cell] <= value <= edges[cell + 1]:
                return float(before[0] + mass[cell] * min(2.0 * abs(value - mid) / width, 1.0))
            continue
        if cell < lo_cell:
            if value >= edges[cell + 1] and value < edges[lo_cell]:
                return float(before[r])                         # in the gap that the hull now spans
            if edges[cell] <= value <= edges[cell + 1]:
                return float(before[r] + mass[cell] * (edges[cell + 1] - value) / width)
            lo_cell = cell
        elif cell > hi_cell:
            if value <= edges[cell] and value > edges[hi_cell + 1]:
                return float(before[r])
            if edges[cell] <= value <= edges[cell + 1]:
                return float(before[r] + mass[cell] * (value - edges[cell]) / width)
            hi_cell = cell
        if edges[lo_cell] <= value <= edges[hi_cell + 1]:
            return float(before[r])
    return 1.0


@dataclass
class QuantityOutput:
    """Output for one quantity (time or position) before calibration."""

    estimate: float               # median of the posterior marginal (probe-based estimate)
    record_only: float            # median of the prior marginal
    lower: float                  # interval at the nominal level, before calibration
    upper: float
    not_recovered: int            # z of Eq. (24): 1 if the half-width exceeds the required precision
    mass: np.ndarray
    prior: np.ndarray
    edges: np.ndarray

    @property
    def half_width(self) -> float:
        return 0.5 * (self.upper - self.lower)

    @property
    def output(self) -> float:
        """Probe-based estimate of a recovered quantity, record-only estimate otherwise."""
        return self.record_only if self.not_recovered else self.estimate

    def level(self, value: float) -> float:
        """Level of ``value`` in the distribution that the calibration of this quantity uses."""
        return level_of(self.prior if self.not_recovered else self.mass, self.edges, value)

    def calibrated(self, level: float) -> Tuple[float, float]:
        """Calibrated interval of Eq. (25): the whole window for an infinite level."""
        if not np.isfinite(level):
            return float(self.edges[0]), float(self.edges[-1])
        return interval(self.prior if self.not_recovered else self.mass, self.edges, level)


def quantity_output(mass, prior, edges, precision: float, alpha: float) -> QuantityOutput:
    lo, hi = interval(mass, edges, 1.0 - alpha)
    z = int(0.5 * (hi - lo) > precision)
    return QuantityOutput(median(mass, edges), median(prior, edges), lo, hi, z, np.asarray(mass, dtype=float),
                          np.asarray(prior, dtype=float), np.asarray(edges, dtype=float))


def outputs(posterior: np.ndarray, prior: np.ndarray, t_edges, x_edges, cfg: OutputConfig):
    """Outputs for the time and the position from the posterior and prior masses of the cells of W."""
    time = quantity_output(posterior.sum(axis=1), prior.sum(axis=1), t_edges, cfg.precision_t, cfg.alpha)
    position = quantity_output(posterior.sum(axis=0), prior.sum(axis=0), x_edges, cfg.precision_x, cfg.alpha)
    return time, position
