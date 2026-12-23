"""Example scenes: a kinematic wave queue behind a blockage and probe vehicles sampled from the traffic.

The generator moves every vehicle by Newell's simplified car-following rule, which reproduces the kinematic wave
model with a triangular flow-density relation. A crash limits the flow past its position from the queue onset to
the release. The output has the input format of this package: probe series, crash records and verified queues.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from .config import Road
from .queue_model import QueuePath, back_from_counts
from .trajectory import Series


@dataclass
class CrashSpec:
    """One simulated crash."""

    x0: float                     # position at which the road is blocked (m)
    t0: float                     # occurrence time (s)
    lag: float                    # onset of the queue minus occurrence (s)
    duration: float               # release minus onset (s)
    share: float                  # flow that can pass during the blockage, as a share of capacity
    t_rep: float = np.nan         # reported time and position
    x_rep: float = np.nan


@dataclass
class Scene:
    """Result of one simulation: all vehicle paths and what is known about every crash."""

    road: Road
    t: np.ndarray                 # seconds of the simulation
    x: np.ndarray                 # positions, shape (vehicles, seconds); NaN outside the road
    crashes: List[CrashSpec]
    queues: List[Optional[QueuePath]] = field(default_factory=list)   # verified queue of every crash

    def shift_time(self, offset: float) -> None:
        """Move all times of the scene, for example to the start of its day."""
        self.t = self.t + offset
        for c in self.crashes:
            c.t0 += offset
            if not np.isnan(c.t_rep):
                c.t_rep += offset
        self.queues = [None if q is None else QueuePath(q.x0, q.t_onset + offset, q.t_release + offset, q.step,
                                                        q.lengths, q.w) for q in self.queues]


def simulate(road: Road, length: float, t_end: float, demand, crashes: Sequence[CrashSpec],
             queue_step: float = 10.0) -> Scene:
    """Simulate one direction of a road of the given length for ``t_end`` seconds.

    ``demand`` is the arrival flow at the upstream end (veh/s) as a function of the time. The simulation step is
    one second, which requires w * kj = 1 veh/s for the road.
    """
    if abs(road.w * road.kj - 1.0) > 1e-9:
        raise ValueError("the simulation step of one second needs w * kj = 1 veh/s")
    spacing = 1.0 / road.kj
    t = np.arange(int(t_end), dtype=float)
    cum = np.cumsum(np.clip(demand(t), 0.0, road.capacity * 0.98))
    n_veh = int(cum[-1])
    enter = np.searchsorted(cum, np.arange(1, n_veh + 1))            # second at which each vehicle enters
    x = np.full((n_veh, t.size), np.nan)
    pos = np.full(n_veh, np.nan)
    order = np.argsort([c.x0 for c in crashes])
    sites = [crashes[i] for i in order]
    passed = [0] * len(sites)                                         # vehicles that have passed each site
    credit = [0.0] * len(sites)
    departures = np.zeros((len(sites), t.size))
    index = np.arange(n_veh)
    for step in range(t.size):
        moving = enter < step                                        # entered at an earlier second
        lead = np.concatenate(([np.inf], pos[:-1])) - spacing        # leader one step ago, minus the jam spacing
        new = np.where(moving, np.minimum(pos + road.u, lead), np.nan)
        starting = enter == step
        new[starting] = np.minimum(0.0, lead[starting])
        for j, c in enumerate(sites):
            if c.t0 + c.lag <= step < c.t0 + c.lag + c.duration and c.share < 1.0:
                credit[j] = min(credit[j] + c.share * road.capacity, 1.0)
                nxt = passed[j]
                if nxt < n_veh and new[nxt] > c.x0 and credit[j] >= 1.0:
                    credit[j] -= 1.0
                    passed[j] += 1
                held = (index >= passed[j]) & (new > c.x0)
                new[held] = c.x0
            else:
                credit[j] = 0.0
                passed[j] = int(np.sum(new > c.x0))
            departures[j, step] = passed[j]
        pos = np.where(moving, np.maximum(new, pos), new)
        x[:, step] = np.where(pos <= length, pos, np.nan)
    scene = Scene(road, t, x, list(crashes))
    arrivals = np.array([(enter <= s).sum() for s in range(t.size)], dtype=float)
    for c in crashes:
        j = sites.index(c)
        up = [s.x0 for s in sites if s.x0 < c.x0]
        x_up = max(up) + 1.0 if up else 0.0
        arr = departures[sites.index(max((s for s in sites if s.x0 < c.x0), key=lambda s: s.x0))] if up else arrivals
        t_q, t_c = c.t0 + c.lag, c.t0 + c.lag + c.duration
        steps = np.arange(t_q, t.size - 1, queue_step)
        lengths = (back_from_counts(steps, t, arr, departures[j], x_up, c.x0, road) if steps.size
                   else np.zeros(0))
        if steps.size < 2 or lengths.max() < 2 * spacing:
            scene.queues.append(None)
            continue
        lengths[0] = 0.0
        q = QueuePath(c.x0, float(t_q), float(t_c), queue_step, lengths, road.w)
        keep = int(np.searchsorted(q.times, q.t_end, side="left")) + 1
        scene.queues.append(QueuePath(c.x0, float(t_q), float(t_c), queue_step, lengths[:max(keep, 2)], road.w))
    return scene


def probe_series(scene: Scene, share: float, rng: np.random.Generator, x_from: float, x_to: float, t_from: float,
                 t_to: float, smooth: int = 7, pos_noise: float = 3.0, speed_noise: float = 0.3,
                 missing: float = 0.05, gap: float = 3.0, uniforms: Optional[np.ndarray] = None) -> List[Series]:
    """Series of the probe vehicles inside a window of positions and times.

    Each vehicle is a probe with probability ``share`` (or where its number in ``uniforms`` is below ``share``). The
    paths are smoothed over ``smooth`` seconds so that speeds change gradually; positions and speeds get random
    errors, and seconds are dropped in gaps with a mean length of ``gap`` seconds.
    """
    n_veh = scene.x.shape[0]
    u = rng.random(n_veh) if uniforms is None else uniforms
    out = []
    kernel = np.ones(smooth) / smooth
    for i in np.flatnonzero(u < share):
        path = scene.x[i]
        valid = np.flatnonzero(~np.isnan(path))
        if valid.size < 3 * smooth:
            continue
        seg = path[valid[0]:valid[-1] + 1]
        padded = np.concatenate([seg[0] + (np.arange(-(smooth // 2), 0)) * (seg[1] - seg[0]), seg,
                                 seg[-1] + np.arange(1, smooth // 2 + 1) * (seg[-1] - seg[-2])])
        sm = np.convolve(padded, kernel, mode="valid")
        speed = np.gradient(sm)
        tt = scene.t[valid[0]:valid[-1] + 1]
        inside = (sm >= x_from) & (sm <= x_to) & (tt >= t_from) & (tt <= t_to)
        if inside.sum() < 20:
            continue
        tt, sm, speed = tt[inside], sm[inside], speed[inside]
        drop = np.zeros(tt.size, dtype=bool)
        k = 0
        while k < tt.size:
            if rng.random() < missing / gap:
                n_gap = 1 + rng.geometric(1.0 / gap)
                drop[k:k + n_gap] = True
                k += n_gap
            k += 1
        drop[0] = drop[-1] = False
        keep = ~drop
        xs = sm[keep] + rng.normal(0.0, pos_noise, keep.sum())
        vs = np.clip(speed[keep] + rng.normal(0.0, speed_noise, keep.sum()), 0.0, None)
        out.append(Series.from_points(int(i), tt[keep], xs, vs))
    return out


def report(crash: CrashSpec, rng: np.random.Generator, marker: float = 100.0) -> None:
    """Give a crash a reported time and position: a late or sometimes early time and a nearby marker."""
    if rng.random() < 0.85:
        delay = rng.lognormal(np.log(200.0), 0.5)
    else:
        delay = -rng.exponential(60.0)
    crash.t_rep = float(np.round(crash.t0 + delay))
    crash.x_rep = float(np.round((crash.x0 + rng.laplace(0.0, 90.0)) / marker) * marker)
