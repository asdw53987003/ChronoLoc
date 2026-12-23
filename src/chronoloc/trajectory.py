"""Probe vehicle series inside one observation window (Sections 3.1, 3.3.1 and S1.2)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import EncoderConfig


@dataclass
class Series:
    """Second-by-second series of one probe vehicle.

    Second ``k`` (0-based here, 1-based in the paper) has the time ``t0 + k``. ``has[k]`` is the indicator m_ik of a
    data point; ``x`` and ``v`` are NaN at missing seconds. The first and the last second always have data.
    """

    vehicle: object
    t0: float
    has: np.ndarray
    x: np.ndarray
    v: np.ndarray

    @classmethod
    def from_points(cls, vehicle, t, x, v) -> "Series":
        """Build a series from data points (times in s, positions in m, speeds in m/s).

        Times are rounded to whole seconds. A position upstream of the one before it is set equal to it, which keeps
        the path from moving upstream.
        """
        t = np.round(np.asarray(t, dtype=float)).astype(np.int64)
        order = np.argsort(t, kind="stable")
        t, x, v = t[order], np.asarray(x, dtype=float)[order], np.asarray(v, dtype=float)[order]
        keep = np.concatenate(([True], np.diff(t) > 0))
        t, x, v = t[keep], x[keep], v[keep]
        if t.size == 0:
            raise ValueError("a series needs at least one data point")
        x = np.maximum.accumulate(x)
        k = (t - t[0]).astype(int)
        n = int(k[-1]) + 1
        has = np.zeros(n, dtype=bool)
        xs = np.full(n, np.nan)
        vs = np.full(n, np.nan)
        has[k], xs[k], vs[k] = True, x, v
        return cls(vehicle, float(t[0]), has, xs, vs)

    # ------------------------------------------------------------------ basic properties
    @property
    def n_seconds(self) -> int:
        """K_i."""
        return int(self.has.size)

    @property
    def times(self) -> np.ndarray:
        return self.t0 + np.arange(self.n_seconds, dtype=float)

    @property
    def t_first(self) -> float:
        return self.t0

    @property
    def t_last(self) -> float:
        return self.t0 + self.n_seconds - 1

    def path(self, t):
        """x_i(t): the data points joined by straight lines (NaN outside the recorded span)."""
        t = np.asarray(t, dtype=float)
        tt = self.times[self.has]
        out = np.interp(t, tt, self.x[self.has])
        return np.where((t < self.t_first) | (t > self.t_last), np.nan, out)

    def crop(self, start: int) -> "Series":
        """Series without its first ``start`` seconds (moved to the next second with data)."""
        idx = np.flatnonzero(self.has)
        idx = idx[idx >= start]
        if idx.size == 0:
            raise ValueError("crop leaves no data point")
        s = int(idx[0])
        return Series(self.vehicle, self.t0 + s, self.has[s:].copy(), self.x[s:].copy(), self.v[s:].copy())

    # ------------------------------------------------------------------ encoder input
    def features(self, cfg: EncoderConfig) -> np.ndarray:
        """g_ik = (v / v_s, dv / a_s, m) for every second; zeros at missing seconds."""
        k = self.n_seconds
        g = np.zeros((k, 3), dtype=np.float32)
        v = np.where(self.has, self.v, 0.0)
        dv = np.zeros(k)
        both = self.has[1:] & self.has[:-1]          # zero at the first second and after a gap
        dv[1:][both] = (self.v[1:] - self.v[:-1])[both]
        g[:, 0] = v / cfg.v_scale
        g[:, 1] = dv / cfg.a_scale
        g[:, 2] = self.has
        return g

    def unit_offsets(self, cfg: EncoderConfig):
        """Time elapsed and distance travelled since the first second, at the first second of every unit."""
        n_units = int(np.ceil(self.n_seconds / cfg.unit_len))
        first = np.arange(n_units) * cfg.unit_len
        t = self.times[first]
        return (t - self.t0).astype(np.float32), (self.path(t) - self.x[0]).astype(np.float32)

    def scoring_set(self, cfg: EncoderConfig) -> np.ndarray:
        """B_i: the seconds that the entry and exit heads score (Section S1.2).

        It holds the seconds with data of every unit whose mean speed differs from that of the unit before by more
        than ``dv_units`` and of the units next to it, and the last second with data before each downward crossing
        of ``v_free`` and each upward crossing of ``v_slow``.
        """
        k, p = self.n_seconds, cfg.unit_len
        n_units = int(np.ceil(k / p))
        pad = n_units * p - k
        v = np.concatenate([np.where(self.has, self.v, np.nan), np.full(pad, np.nan)]).reshape(n_units, p)
        cnt = np.sum(~np.isnan(v), axis=1)
        mean = np.where(cnt > 0, np.nansum(v, axis=1) / np.maximum(cnt, 1), np.nan)
        change = np.zeros(n_units, dtype=bool)
        change[1:] = np.abs(mean[1:] - mean[:-1]) > cfg.dv_units       # NaN compares False
        near = change.copy()
        near[:-1] |= change[1:]
        near[1:] |= change[:-1]
        in_set = np.repeat(near, p)[:k] & self.has
        idx = np.flatnonzero(self.has)
        vv = self.v[idx]
        down = (vv[:-1] >= cfg.v_free) & (vv[1:] < cfg.v_free)
        up = (vv[:-1] < cfg.v_slow) & (vv[1:] >= cfg.v_slow)
        in_set[idx[:-1][down | up]] = True
        return in_set

    # ------------------------------------------------------------------ helpers for picks
    def mean_speed(self, k_from: int, k_to: int) -> float:
        """Mean speed over the seconds with data in [k_from, k_to] (NaN if there is none)."""
        k_from, k_to = max(k_from, 0), min(k_to, self.n_seconds - 1)
        if k_to < k_from:
            return float("nan")
        seg = self.v[k_from:k_to + 1]
        seg = seg[self.has[k_from:k_to + 1]]
        return float(seg.mean()) if seg.size else float("nan")

    def gap_before(self, k: int) -> float:
        """Length of the gap of missing seconds that ends at second k (0 if there is none)."""
        j = k - 1
        while j >= 0 and not self.has[j]:
            j -= 1
        return float(k - 1 - j) if j >= 0 else 0.0


def thin(series_list, share: float, rng: np.random.Generator, uniforms: Optional[dict] = None):
    """Keep each vehicle with probability ``share``.

    With ``uniforms`` (vehicle -> number in [0, 1)), the samples of one draw are nested: a vehicle kept at a share
    is kept at every larger share.
    """
    out = []
    for s in series_list:
        u = uniforms[s.vehicle] if uniforms is not None else rng.random()
        if u < share:
            out.append(s)
    return out
