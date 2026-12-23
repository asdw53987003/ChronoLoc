"""Queue model of the decoding layer (Sections 3.4.1, S1.3 and A.1).

Lengths are measured upstream from the crash position x0: a queue of length L has its back at x0 - L. The front
stays at x0 until the release t_c and then moves upstream at the wave speed, Eq. (8).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch

from .config import Road


def back_speed(q_arrive, q_queue, road: Road):
    """s of Eq. (9): speed of the back, positive when the back moves upstream."""
    den = road.kj - q_queue / road.w - q_arrive / road.u
    num = q_arrive - q_queue
    if isinstance(den, torch.Tensor):
        return torch.where(den.abs() > 1e-12, num / den.clamp_min(1e-12), torch.zeros_like(num))
    den = np.asarray(den, dtype=float)
    return np.where(np.abs(den) > 1e-12, num / np.where(np.abs(den) > 1e-12, den, 1.0), 0.0)


def front_offset(t, t_release: float, w: float):
    """Distance of the front upstream of x0 at time t, from Eq. (8)."""
    return w * np.maximum(np.asarray(t, dtype=float) - t_release, 0.0)


def flow_states(road: Road, q_hist: float, arrival_levels, discharge_levels, q_max: Optional[float] = None):
    """Arrival flow q_a and flow in the queue q_d for every pair of flow states, and the speed of the back."""
    qc = road.capacity
    q_max = qc if q_max is None else q_max
    qa = np.minimum(q_hist * np.exp(np.asarray(arrival_levels, dtype=float)), q_max)
    qd = np.asarray(discharge_levels, dtype=float) * qc
    s = back_speed(qa[:, None], qd[None, :], road)
    return qa, qd, s


def length_transition(n_lengths: int, length_step: float, step: float, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """P_L: the two grid lengths that enclose the length after one step, and the probability of the longer one.

    The length after one step is L + s * step, kept within the grid; the two probabilities keep it as the mean.
    Returns ``lower`` (index of the shorter grid length) and ``p_upper`` with the shape (lengths, arrival, discharge).
    """
    lengths = np.arange(n_lengths)[:, None, None] * length_step
    target = np.clip(lengths + s[None] * step, 0.0, (n_lengths - 1) * length_step) / length_step
    lower = np.minimum(np.floor(target + 1e-12).astype(np.int64), n_lengths - 1)
    p_upper = np.clip(target - lower, 0.0, 1.0)
    p_upper[lower == n_lengths - 1] = 0.0
    p_upper[p_upper < 1e-12] = 0.0
    return lower, p_upper


def ar1_matrix(levels: torch.Tensor, coef: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    """P_a: first-order autoregression of the arrival state on its grid (rows sum to one)."""
    mean = coef * levels.unsqueeze(1)
    logit = -0.5 * ((levels.unsqueeze(0) - mean) / sd) ** 2
    return torch.softmax(logit, dim=1)


def redraw_matrix(p_redraw: torch.Tensor, level_probs: torch.Tensor) -> torch.Tensor:
    """P_d: keep the level or, with probability p_d, draw a new one from pi_d."""
    n = level_probs.shape[0]
    eye = torch.eye(n, dtype=level_probs.dtype, device=level_probs.device)
    return (1.0 - p_redraw) * eye + p_redraw * level_probs.unsqueeze(0)


def stationary(matrix: torch.Tensor) -> torch.Tensor:
    """Stationary distribution of a transition matrix.

    Raises ``FloatingPointError`` if the chain is so close to a reducible one that the result is not a distribution
    that the matrix leaves unchanged.
    """
    n = matrix.shape[0]
    a = matrix.t() - torch.eye(n, dtype=matrix.dtype, device=matrix.device)
    a = torch.cat([a[:-1], torch.ones(1, n, dtype=matrix.dtype, device=matrix.device)], dim=0)
    rhs = torch.zeros(n, dtype=matrix.dtype, device=matrix.device)
    rhs[-1] = 1.0
    pi = torch.linalg.solve(a, rhs)
    with torch.no_grad():
        ok = bool(torch.isfinite(pi).all()) and float(pi.min()) > -1e-9 and float((pi @ matrix - pi).abs().max()) < 1e-8
    if not ok:
        raise FloatingPointError("the stationary distribution of the flow states is not defined numerically")
    return pi.clamp_min(0.0) / pi.clamp_min(0.0).sum()


@dataclass
class QueuePath:
    """One queue: crash position, onset, release and the length of the queue at the times of its steps.

    ``lengths[m]`` is the length at ``t_onset + m * step``; the back moves in a straight line within a step. The
    queue ends where the back meets the front after the release, or with its last step.
    """

    x0: float
    t_onset: float
    t_release: float
    step: float
    lengths: np.ndarray
    w: float

    @property
    def times(self) -> np.ndarray:
        return self.t_onset + self.step * np.arange(self.lengths.size)

    @property
    def t_end(self) -> float:
        t, length = self.times, np.asarray(self.lengths, dtype=float)
        f0 = self.w * (t - self.t_release)                    # offset of the front; negative before the release
        ended = np.flatnonzero((f0 >= 0) & (length <= f0))
        if ended.size == 0:
            return float(t[-1])
        m = int(ended[0])
        if m == 0:
            return float(t[0])
        closing = self.w * self.step - (length[m] - length[m - 1])
        share = (length[m - 1] - f0[m - 1]) / closing if closing > 0 else 1.0
        return float(t[m - 1] + self.step * min(max(share, 0.0), 1.0))

    def length_at(self, t):
        return np.interp(np.asarray(t, dtype=float), self.times, self.lengths, left=0.0, right=0.0)

    def back(self, t):
        return self.x0 - self.length_at(t)

    def front(self, t):
        return self.x0 - front_offset(t, self.t_release, self.w)

    def same_as(self, other: Optional["QueuePath"], tol_t: float = 1e-6, tol_x: float = 1e-6) -> bool:
        if other is None:
            return False
        return (abs(self.x0 - other.x0) <= tol_x and abs(self.t_onset - other.t_onset) <= tol_t
                and abs(self.t_release - other.t_release) <= tol_t and self.lengths.size == other.lengths.size
                and bool(np.allclose(self.lengths, other.lengths, atol=tol_x)))


def back_from_counts(t_eval, t, arrivals, departures, x_up: float, x0: float, road: Road, grid: float = 5.0,
                     tol: float = 0.5) -> np.ndarray:
    """Length of the queue at the times ``t_eval`` from cumulative counts, Eq. (A.1).

    ``arrivals`` are the cumulative arrivals at ``x_up`` and ``departures`` the cumulative departures at ``x0``, both
    at the times ``t``. A point is in the queue when the count propagated back from the site is the smaller one by
    more than ``tol`` vehicles, and the back is the most upstream such point.
    """
    t = np.asarray(t, dtype=float)
    xs = np.arange(x0, x_up - 1e-9, -grid)                      # from the site upstream
    out = np.zeros(len(t_eval))
    for i, ti in enumerate(np.asarray(t_eval, dtype=float)):
        free = np.interp(ti - (xs - x_up) / road.u, t, arrivals, left=arrivals[0])
        held = np.interp(ti - (x0 - xs) / road.w, t, departures, left=departures[0]) + road.kj * (x0 - xs)
        queued = held < free - tol
        if queued.any():
            out[i] = x0 - xs[np.flatnonzero(queued)[-1]]
    return out


def relate_path(t_points: np.ndarray, x_points: np.ndarray, queue: QueuePath):
    """How the recorded path of a vehicle meets a queue.

    Returns ``None`` if it stays out of the queue, ``("back", m, t_meet)`` if it is upstream of the back at the start
    of the recorded part of step m and no longer so at its end, and ``("inside", m, t_first)`` if its first data
    point lies between the back and the front.
    """
    times, lengths = queue.times, np.asarray(queue.lengths, dtype=float)
    if times.size < 2:
        return None
    t_first, t_last = float(t_points[0]), float(t_points[-1])
    t_end = queue.t_end
    if queue.t_onset <= t_first < t_end:
        p = float(x_points[0])
        if queue.back(t_first) <= p <= queue.front(t_first):
            m = min(int((t_first - queue.t_onset) // queue.step), times.size - 2)
            if not (lengths[m] == 0.0 and lengths[m + 1] == 0.0):
                return ("inside", m, t_first)
    t_a = np.maximum(times[:-1], t_first)
    t_b = np.minimum(np.minimum(times[1:], t_last), t_end)
    ok = t_b > t_a
    ok &= ~((lengths[:-1] == 0.0) & (lengths[1:] == 0.0))       # no evidence while the queue is empty
    if not ok.any():
        return None
    p_a = np.interp(t_a, t_points, x_points)
    p_b = np.interp(t_b, t_points, x_points)
    meets = ok & (p_a < queue.back(t_a)) & (p_b >= queue.back(t_b))
    if not meets.any():
        return None
    m = int(np.flatnonzero(meets)[0])
    return ("back", m, float(times[m]))
