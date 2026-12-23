"""Labeled passages of a series from verified queues (Section S1.2)."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from .config import EncoderConfig
from .queue_model import QueuePath, relate_path
from .trajectory import Series


def _slow_episode(series: Series, k_slow: int, cfg: EncoderConfig, begins_inside: bool) -> Tuple[int, int]:
    """Passage around the slow second ``k_slow``.

    The entry point is the last second with data at or above ``v_free`` before it (unrecorded if there is none or
    the series begins inside the queue). The exit point is the last second below ``v_slow`` before the speed
    returns to ``v_return`` (unrecorded if it does not return).
    """
    k = series.n_seconds
    v = np.where(series.has, series.v, np.nan)
    a = 0
    if not begins_inside:
        fast = np.flatnonzero(v[:k_slow] >= cfg.v_free)
        a = int(fast[-1]) if fast.size else 0
    back = np.flatnonzero(v[k_slow:] >= cfg.v_return)
    if back.size == 0:
        return a, k
    k_ret = k_slow + int(back[0])
    slow = np.flatnonzero(v[:k_ret] < cfg.v_slow)
    return a, int(slow[-1])


def label_series(series: Series, queues: Sequence[QueuePath], cfg: EncoderConfig):
    """Labeled passages of one series and the mask of the seconds whose slowdown the queues leave unexplained.

    A vehicle crosses a verified queue if its path enters the area between the back and the front after the onset
    and before the queue ends. A vehicle that crosses a queue without falling below ``v_slow`` has no passage.
    """
    k = series.n_seconds
    t = series.times
    v = np.where(series.has, series.v, np.nan)
    tt, xx = t[series.has], series.x[series.has]
    labeled: List[Tuple[int, int]] = []
    for q in queues:
        rel = relate_path(tt, xx, q)
        if rel is None:
            continue
        x = np.where(series.has, series.x, np.nan)
        inside = (t >= q.t_onset) & (t <= q.t_end) & (x >= q.back(t)) & (x <= q.front(t))
        slow = np.flatnonzero(inside & (v < cfg.v_slow))
        if slow.size == 0:
            continue
        a, b = _slow_episode(series, int(slow[0]), cfg, rel[0] == "inside")
        if b > a and all(b <= la or a >= lb for la, lb in labeled):
            labeled.append((a, b))
    labeled.sort()
    covered = np.zeros(k, dtype=bool)
    for a, b in labeled:
        covered[a:b + 1] = True
    masked = np.zeros(k, dtype=bool)
    slow_all = np.flatnonzero((v < cfg.v_slow) & ~covered)
    done = -1
    for ks in slow_all:
        if ks <= done:
            continue
        a, b = _slow_episode(series, int(ks), cfg, False)
        lo, hi = max(a - cfg.unit_len, 0), min(b + cfg.unit_len, k - 1)
        masked[lo:hi + 1] = True
        done = b
    masked &= ~covered
    for a, b in labeled:                       # the seconds that fix a labeled passage stay restricted
        if a > 0:
            masked[a - 1] = False
        if b < k:
            masked[b] = False
    return labeled, masked
