"""Quantities estimated on the training crashes (Sections 3.5 and 4.6).

The distributions of the two reporting errors, of the lag and of the time from the onset to the release are
smoothed empirical distributions: a Gaussian kernel estimate on a grid mixed with a small uniform share, so that
no value inside its bounds has probability zero.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .config import Config


class GridDensity:
    """Smoothed empirical density on [lo, hi]."""

    def __init__(self, samples: Sequence[float], lo: float, hi: float, n_grid: int = 512, floor: float = 0.02,
                 bandwidth: Optional[float] = None):
        x = np.asarray(samples, dtype=float)
        x = x[(x >= lo) & (x <= hi)]
        self.lo, self.hi = float(lo), float(hi)
        self.edges = np.linspace(lo, hi, n_grid + 1)
        mid = 0.5 * (self.edges[1:] + self.edges[:-1])
        if x.size >= 2:
            spread = min(x.std(ddof=1), (np.percentile(x, 75) - np.percentile(x, 25)) / 1.349)
            if not spread > 0:
                spread = x.std(ddof=1)
            bw = bandwidth if bandwidth is not None else 1.06 * spread * x.size ** (-0.2)
            bw = max(float(bw), 1.5 * (hi - lo) / n_grid)
            dens = np.exp(-0.5 * ((mid[:, None] - x[None, :]) / bw) ** 2).sum(axis=1)
        elif x.size == 1:
            bw = 0.05 * (hi - lo)
            dens = np.exp(-0.5 * ((mid - x[0]) / bw) ** 2)
        else:
            dens = np.ones(n_grid)
        mass = dens / dens.sum()
        self.mass = (1.0 - floor) * mass + floor / n_grid
        self.cum = np.concatenate(([0.0], np.cumsum(self.mass)))
        self.cum[-1] = 1.0

    def cdf(self, value):
        return np.interp(np.asarray(value, dtype=float), self.edges, self.cum, left=0.0, right=1.0)

    def mass_between(self, a, b):
        return np.clip(self.cdf(b) - self.cdf(a), 0.0, None)


@dataclass
class Estimates:
    """Everything the decoding layer takes from the training crashes besides its trained parameters."""

    time_error: GridDensity            # reported minus actual time (s)
    position_error: GridDensity        # reported minus actual position (m)
    lag: GridDensity                   # onset minus occurrence (s)
    duration: GridDensity              # release minus onset (s)
    p_no_queue: float                  # pi_0
    candidate_shares: np.ndarray       # pi_bar_m, m = 0, ..., M
    median_shift: float = 0.0          # median distance in time from the entry pick to the crossing point (s)

    @classmethod
    def fit(cls, cfg: Config, time_errors, position_errors, lags, durations, has_queue, assigned_counts,
            shifts=()) -> "Estimates":
        """Estimate from the training crashes of one fold.

        ``lags`` and ``durations`` come from the crashes with a queue, ``has_queue`` holds one flag per crash,
        ``assigned_counts`` the number of candidates to which the labeled passages of each training series are
        assigned, and ``shifts`` the crossing-point shifts found on the training vehicles.
        """
        w, d = cfg.window, cfg.decoder
        m = cfg.encoder.max_passages
        has_queue = np.asarray(has_queue, dtype=bool)
        counts = np.bincount(np.asarray(assigned_counts, dtype=int), minlength=m + 1)[:m + 1].astype(float)
        shares = (counts + 0.5) / (counts.sum() + 0.5 * (m + 1))
        shifts = np.asarray(shifts, dtype=float)
        shifts = shifts[np.isfinite(shifts)]
        return cls(
            time_error=GridDensity(time_errors, -w.t_after, w.t_before),
            position_error=GridDensity(position_errors, -w.x_downstream, w.x_upstream),
            lag=GridDensity(lags, 0.0, d.lag_max),
            duration=GridDensity(durations, 0.0, d.duration_max),
            p_no_queue=float((np.sum(~has_queue) + 0.5) / (has_queue.size + 1.0)),
            candidate_shares=shares,
            median_shift=float(np.median(shifts)) if shifts.size else 0.0,
        )

    # ------------------------------------------------------------------ discretized forms used by the layer
    def time_prior(self, t_rep: float, edges: np.ndarray) -> np.ndarray:
        """Prior mass of the occurrence time between consecutive ``edges``, normalized over them."""
        mass = self.time_error.mass_between(t_rep - edges[1:], t_rep - edges[:-1])
        return mass / mass.sum()

    def position_prior(self, x_rep: float, edges: np.ndarray) -> np.ndarray:
        mass = self.position_error.mass_between(x_rep - edges[1:], x_rep - edges[:-1])
        return mass / mass.sum()

    def lag_pmf(self, step: float, lag_max: float) -> np.ndarray:
        """Probability that a queue with its onset at a step time belongs to a crash k steps earlier, k = 0, 1, ...

        A crash in the step [t, t + step) whose queue starts at the step time t + k * step has a lag in
        ((k - 1) * step, k * step], so entry k is the mass of the lag in this interval (zero for k = 0).
        """
        k = np.arange(int(round(lag_max / step)) + 1) * step
        mass = self.lag.mass_between(k - step, k)
        return mass / mass.sum()

    def release_mass(self, t_onset: np.ndarray, releases: np.ndarray) -> np.ndarray:
        """f_D of Eq. (19) for every onset and every evaluated release time (Section S1.3).

        The probability that onset + D falls between the midpoints from a release time to its neighbors; the lower
        end is the onset for the first release time after it, and the last release time has no upper end. Each row
        sums to one if a release time follows the onset.
        """
        releases = np.asarray(releases, dtype=float)
        t_onset = np.asarray(t_onset, dtype=float)[:, None]
        mid = 0.5 * (releases[1:] + releases[:-1])
        lower = np.concatenate(([-np.inf], mid))[None, :]
        upper = np.concatenate((mid, [np.inf]))[None, :]
        after = releases[None, :] > t_onset
        first = after & ~np.concatenate((np.zeros((t_onset.shape[0], 1), bool), after[:, :-1]), axis=1)
        lower = np.where(first, t_onset, np.maximum(lower, t_onset))
        mass = self.duration.cdf(upper - t_onset) - self.duration.cdf(lower - t_onset)
        mass = np.where(np.isinf(upper), 1.0 - self.duration.cdf(lower - t_onset), mass)
        return np.where(after, np.clip(mass, 0.0, None), 0.0)


def gantry_scales(errors: Sequence[float], flows: Sequence[float], n_classes: int = 3):
    """Error scale of a gantry arrival in classes of the arrival flow (Section S1.6).

    ``errors`` are the recorded arrival times minus the times at which the verified backs passed the gantry on the
    training crashes, and ``flows`` the arrival flows. Returns the class limits and the Laplace scale (mean absolute
    error) of each class.
    """
    errors, flows = np.asarray(errors, dtype=float), np.asarray(flows, dtype=float)
    cuts = np.quantile(flows, np.arange(1, n_classes) / n_classes)
    cls = np.searchsorted(cuts, flows, side="right")
    overall = float(np.mean(np.abs(errors))) if errors.size else float("nan")
    scales = [float(np.mean(np.abs(errors[cls == c]))) if np.any(cls == c) else overall for c in range(n_classes)]
    return cuts, scales


def gantry_scale_for(flow: float, cuts: Sequence[float], scales: Sequence[float]) -> float:
    """Error scale of the class that holds ``flow``."""
    return float(scales[int(np.searchsorted(np.asarray(cuts, dtype=float), flow, side="right"))])
