"""Shockwave decoding layer (Section 3.4, Algorithm 1, Supplementary Sections S1.1, S1.3 and S1.6).

The layer decodes the candidate passages and the paths of all vehicles of one record jointly through one queue and
returns the posterior of the occurrence time and the crash position over the cells of the search window.

Coordinates. Queue lengths lie on a grid of spacing ``length_step`` and the candidate positions x0 are the centers
of the position cells, so every back position x0 - L falls on one lattice along the road. Which vehicles a
transition of the back meets depends only on the line that the back follows on this lattice, and this geometry is
computed once per record. Within a step the path of a vehicle is taken as the straight line between its positions
at the two ends of the recorded part of the step.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .config import Config, Road
from .evidence import (entry_term, exit_term, likelihood_weights, other_cause, pick_scale, place_weights,
                       series_likelihood)
from .passages import VehicleCandidates
from .priors import Estimates
from .queue_model import QueuePath, ar1_matrix, flow_states, length_transition, redraw_matrix, relate_path, stationary
from .trajectory import Series

BIG = 1e30


@dataclass
class Record:
    """One crash record: reported time (s) and position (m) on a roadway."""

    crash: object
    t_rep: float
    x_rep: float
    route: object = None
    day: object = None


@dataclass
class GantryArrival:
    """Arrival of a queue at a gantry, used as one more observation (Section S1.6)."""

    x: float            # position of the gantry (m)
    t: float            # minute in which the queue is taken to arrive (s)
    scale: float        # error scale of this time (s)


@dataclass
class Observations:
    """Paths and candidate passages of the probe vehicles of one record."""

    series: List[Series]
    candidates: List[VehicleCandidates]


class Grid:
    """Steps, queue lengths, cells of the search window and the lattice of back positions for one record."""

    def __init__(self, record: Record, cfg: Config, road: Road):
        cfg.check()
        w, d = cfg.window, cfg.decoder
        self.step, self.dl = d.step, d.length_step
        self.t_start = record.t_rep - w.t_before
        self.n_steps = int(round(w.duration / d.step))
        self.n_occ = int(round((w.t_before + w.t_after) / d.step))      # steps in which the crash can occur
        self.n_lag = int(round(d.lag_max / d.step))
        self.n_onset = min(self.n_occ + self.n_lag, self.n_steps)       # steps at which a queue can start
        self.per_cell = int(round(w.cell_t / d.step))
        self.n_t = self.n_occ // self.per_cell
        self.n_x = int(round((w.x_upstream + w.x_downstream) / w.cell_x))
        self.t_edges = self.t_start + w.cell_t * np.arange(self.n_t + 1)
        self.x_edges = record.x_rep - w.x_upstream + w.cell_x * np.arange(self.n_x + 1)
        self.x_cells = 0.5 * (self.x_edges[1:] + self.x_edges[:-1])
        self.ratio = int(round(w.cell_x / d.length_step))
        self.n_len = int(np.ceil(w.length / d.length_step)) + 1
        self.x_min = self.x_cells[0] - (self.n_len - 1) * self.dl       # lattice index 0
        self.n_lat = self.n_len + (self.n_x - 1) * self.ratio
        self.site = (self.n_len - 1) + np.arange(self.n_x) * self.ratio  # lattice index of every x0
        self.k_min = -int(np.ceil(road.u * d.step / d.length_step)) - 1
        self.k_max = int(np.ceil(road.w * d.step / d.length_step)) + 1
        self.ks = np.arange(self.k_min, self.k_max + 1)
        self.span_t = w.duration
        self.length = w.length

    def time(self, n):
        return self.t_start + self.step * np.asarray(n, dtype=float)


# ------------------------------------------------------------------------------------------------- geometry
@dataclass
class Geometry:
    """Which vehicles each transition of the back meets, on the lattice of back positions.

    C entries: the vehicle is upstream of the back at the start of the recorded part of the step and no longer so
    at its end. I entries: the vehicle is not upstream of the back at the start and upstream of it at the end,
    which makes the transition inadmissible if the vehicle was inside the queue. All entries are sorted by step.
    """

    c_step: np.ndarray
    c_veh: np.ndarray
    c_lat: np.ndarray
    c_k: np.ndarray
    c_cross: np.ndarray        # relative time within the step at which the path meets the back
    c_off: np.ndarray
    i_step: np.ndarray
    i_lat: np.ndarray
    i_k: np.ndarray
    i_cross: np.ndarray        # relative time at which the back passes the vehicle
    i_start: np.ndarray        # relative time of the start of the recorded part
    i_pos: np.ndarray          # position of the vehicle at that time
    i_off: np.ndarray
    first_step: np.ndarray     # step of the first data point of every vehicle (-1 outside the steps)
    first_rel: np.ndarray
    first_pos: np.ndarray


def _expand(lo: np.ndarray, hi: np.ndarray):
    """Rows and values of the integer ranges [lo, hi] (empty where hi < lo)."""
    n = np.clip(hi - lo + 1, 0, None)
    rows = np.repeat(np.arange(lo.size), n)
    start = np.cumsum(n) - n
    vals = np.arange(int(n.sum())) - np.repeat(start, n) + np.repeat(lo, n)
    return rows, vals


def build_geometry(series: Sequence[Series], grid: Grid) -> Geometry:
    step, dl = grid.step, grid.dl
    v_idx, n_idx, rs, re, ps, pe = [], [], [], [], [], []
    first_step = np.full(len(series), -1, dtype=np.int64)
    first_rel = np.zeros(len(series))
    first_pos = np.zeros(len(series))
    for i, s in enumerate(series):
        t_a, t_b = s.t_first, s.t_last
        n_a = int(np.floor((t_a - grid.t_start) / step + 1e-9))
        n_b = int(np.floor((t_b - grid.t_start) / step + 1e-9))
        if 0 <= n_a < grid.n_steps:
            first_step[i] = n_a
            first_rel[i] = (t_a - grid.time(n_a)) / step
            first_pos[i] = s.x[0]
        n = np.arange(max(n_a, 0), min(n_b, grid.n_steps - 1) + 1)
        if n.size == 0:
            continue
        tau_s = np.maximum(grid.time(n), t_a)
        tau_e = np.minimum(grid.time(n + 1), t_b)
        ok = tau_e > tau_s
        n, tau_s, tau_e = n[ok], tau_s[ok], tau_e[ok]
        v_idx.append(np.full(n.size, i))
        n_idx.append(n)
        rs.append((tau_s - grid.time(n)) / step)
        re.append((tau_e - grid.time(n)) / step)
        ps.append(s.path(tau_s))
        pe.append(s.path(tau_e))
    if v_idx:
        v_idx, n_idx = np.concatenate(v_idx), np.concatenate(n_idx)
        rs, re, ps, pe = map(np.concatenate, (rs, re, ps, pe))
    else:
        v_idx = n_idx = np.zeros(0, dtype=np.int64)
        rs = re = ps = pe = np.zeros(0)
    cs, ci = [], []
    for k in grid.ks:
        a = ps + k * dl * rs                 # back above this position: vehicle upstream of the back at the start
        b = pe + k * dl * re                 # back at or below this position: not upstream at the end
        lo = np.floor((a - grid.x_min) / dl + 1e-9).astype(np.int64) + 1
        hi = np.floor((b - grid.x_min) / dl + 1e-9).astype(np.int64)
        rows, lat = _expand(np.clip(lo, 0, None), np.clip(hi, None, grid.n_lat - 1))
        if rows.size:
            x_lat = grid.x_min + lat * dl
            g_s = x_lat - a[rows]
            g_e = x_lat - b[rows]
            cross = rs[rows] + g_s / np.maximum(g_s - g_e, 1e-12) * (re[rows] - rs[rows])
            cs.append((n_idx[rows], v_idx[rows], lat, np.full(rows.size, k), cross))
        if k < 0:
            lo = np.floor((b - grid.x_min) / dl + 1e-9).astype(np.int64) + 1
            hi = np.floor((a - grid.x_min) / dl + 1e-9).astype(np.int64)
            rows, lat = _expand(np.clip(lo, 0, None), np.clip(hi, None, grid.n_lat - 1))
            if rows.size:
                x_lat = grid.x_min + lat * dl
                g_s = x_lat - a[rows]
                g_e = x_lat - b[rows]
                cross = rs[rows] + (-g_s) / np.maximum(g_e - g_s, 1e-12) * (re[rows] - rs[rows])
                ci.append((n_idx[rows], lat, np.full(rows.size, k), cross, rs[rows], ps[rows]))

    def pack(parts, width, n_int):
        if not parts:
            return [np.zeros(0, dtype=np.int64 if j < n_int else float) for j in range(width)]
        cols = [np.concatenate([p[j] for p in parts]) for j in range(width)]
        order = np.argsort(cols[0], kind="stable")
        return [c[order] for c in cols]

    c = pack(cs, 5, 4)
    i_ = pack(ci, 6, 3)
    c_off = np.searchsorted(c[0], np.arange(grid.n_steps + 1))
    i_off = np.searchsorted(i_[0], np.arange(grid.n_steps + 1))
    return Geometry(c[0], c[1], c[2], c[3] - grid.k_min, c[4], c_off,
                    i_[0], i_[1], i_[2].astype(np.int64) - grid.k_min, i_[3], i_[4], i_[5], i_off,
                    first_step, first_rel, first_pos)


# ------------------------------------------------------------------------------------------------- results
@dataclass
class Decoded:
    """Output of the decoding layer for one record."""

    grid: Grid
    log_post: torch.Tensor            # log posterior mass of the cells, shape (time cells, position cells)
    prior: np.ndarray                 # prior mass of the cells
    p_no_queue: float                 # posterior probability that no queue formed
    log_evidence: torch.Tensor        # log Lambda by onset step and position

    @property
    def posterior(self) -> np.ndarray:
        return torch.exp(self.log_post).detach().cpu().numpy()


# ------------------------------------------------------------------------------------------------- the layer
class ShockwaveDecoder(nn.Module):
    """Decoding layer with its trained parameters c_a, sigma_a, p_d, pi_d, gamma, epsilon_0 and lambda_sigma."""

    def __init__(self, cfg: Config = Config(), dtype=torch.float64):
        super().__init__()
        self.cfg = cfg
        self.dtype = dtype
        d = cfg.decoder

        def logit(p):
            return float(np.log(p / (1 - p)))

        def inv_softplus(y):
            return float(np.log(np.expm1(y)))

        levels = np.asarray(d.arrival_levels, dtype=float)
        # sigma_a stays above a share of the spacing of the levels, below which the chain of the arrival states
        # hardly moves and its stationary distribution is not defined numerically
        self.ar_sd_min = d.min_ar_sd_ratio * float(np.min(np.diff(levels))) if levels.size > 1 else 0.0
        self.raw_ar_coef = nn.Parameter(torch.tensor(logit(d.init_ar_coef), dtype=dtype))
        self.raw_ar_sd = nn.Parameter(torch.tensor(inv_softplus(max(d.init_ar_sd - self.ar_sd_min, 1e-3)),
                                                   dtype=dtype))
        self.raw_redraw = nn.Parameter(torch.tensor(logit(d.init_redraw), dtype=dtype))
        self.level_logits = nn.Parameter(torch.zeros(len(d.discharge_levels), dtype=dtype))
        self.raw_miss = nn.Parameter(torch.tensor(logit(d.init_miss), dtype=dtype))
        self.raw_other = nn.Parameter(torch.tensor(logit(d.init_other), dtype=dtype))
        self.raw_scale = nn.Parameter(torch.tensor(inv_softplus(d.init_scale_factor), dtype=dtype))
        self.register_buffer("arrival_levels", torch.tensor(d.arrival_levels, dtype=dtype))

    # trained parameters in their natural form
    @property
    def ar_coef(self):
        return torch.sigmoid(self.raw_ar_coef)

    @property
    def ar_sd(self):
        return self.ar_sd_min + torch.nn.functional.softplus(self.raw_ar_sd)

    @property
    def redraw(self):
        return torch.sigmoid(self.raw_redraw)

    @property
    def level_probs(self):
        return torch.softmax(self.level_logits, dim=0)

    @property
    def miss(self):
        return torch.sigmoid(self.raw_miss)

    @property
    def other(self):
        return torch.sigmoid(self.raw_other)

    @property
    def scale_factor(self):
        return torch.nn.functional.softplus(self.raw_scale)

    def describe(self) -> Dict[str, object]:
        with torch.no_grad():
            return {"c_a": float(self.ar_coef), "sigma_a": float(self.ar_sd), "p_d": float(self.redraw),
                    "pi_d": [round(float(v), 4) for v in self.level_probs], "gamma": float(self.miss),
                    "epsilon_0": float(self.other), "lambda_sigma": float(self.scale_factor)}

    # ------------------------------------------------------------------ preparation of one record
    def prepare(self, record: Record, road: Road, obs: Observations, est: Estimates,
                others: Sequence[QueuePath] = (), gantry: Optional[GantryArrival] = None,
                geometry: Optional[Geometry] = None) -> "_Problem":
        """Everything of one record that does not depend on the pair (x0, t_c)."""
        cfg, dt = self.cfg, self.dtype
        grid = Grid(record, cfg, road)
        geo = geometry if geometry is not None else build_geometry(obs.series, grid)
        m_max = cfg.encoder.max_passages
        gamma, e = self.miss, other_cause(self.other, m_max)
        share = torch.as_tensor(est.candidate_shares, dtype=dt)
        x_len = grid.length

        cv_of = np.full(len(obs.series), -1, dtype=np.int64)
        cv = [i for i, vc in enumerate(obs.candidates) if vc.candidates]
        cv_of[cv] = np.arange(len(cv))
        n_cv = len(cv)
        zeros = lambda: np.zeros((n_cv, m_max))
        has_in, has_out = np.zeros((n_cv, m_max), bool), np.zeros((n_cv, m_max), bool)
        tau_b, x_b, v_in, tau_out, x_out, v_out = (zeros() for _ in range(6))
        sig_in = [[None] * m_max for _ in range(n_cv)]
        sig_out = [[None] * m_max for _ in range(n_cv)]
        one = torch.ones((), dtype=dt)
        for r, i in enumerate(cv):
            for m, c in enumerate(obs.candidates[i].candidates):
                has_in[r, m], has_out[r, m] = c.has_in, c.has_out
                if c.has_in:
                    tau_b[r, m], x_b[r, m], v_in[r, m] = c.tau_b, c.x_b, c.v_in
                    sig_in[r][m] = pick_scale(c.spread_in.to(dt), c.gap_in, self.scale_factor, cfg.encoder.sigma_min)
                if c.has_out:
                    tau_out[r, m], x_out[r, m], v_out[r, m] = c.tau_out, c.x_out, c.v_out
                    sig_out[r][m] = pick_scale(c.spread_out.to(dt), c.gap_out, self.scale_factor,
                                               cfg.encoder.sigma_min)
        stack = lambda rows: (torch.stack([torch.stack([one if v is None else v for v in row]) for row in rows])
                              if rows else torch.zeros((0, m_max), dtype=dt))
        sig_in_t, sig_out_t = stack(sig_in), stack(sig_out)
        t_last = np.array([obs.series[i].t_last for i in cv])
        x_last = np.array([obs.series[i].x[-1] for i in cv])

        # weights of Eq. (12), or of Eqs. (S.1)-(S.3) with the queues of other records on the path
        meet_times: List[np.ndarray] = []
        max_place = 1
        weights: List[torch.Tensor] = []
        inside_place = np.zeros(n_cv, dtype=np.int64)
        for r, i in enumerate(cv):
            vc, s = obs.candidates[i], obs.series[i]
            n_c = len(vc.candidates)
            omega = likelihood_weights(vc.log_weights.to(dt), share, n_c)
            tt, xx = s.times[s.has], s.x[s.has]
            met = []
            for q in others:
                rel = relate_path(tt, xx, q)
                if rel is not None:
                    met.append((rel[2], rel, q))
            met.sort(key=lambda z: (z[0], z[2].t_onset))
            f = [[self._match(vc.candidates[j], sig_in_t[r, j], sig_out_t[r, j], rel, q, s, x_len)
                  for (_, rel, q) in met] for j in range(n_c)]
            base = series_likelihood(omega, e, gamma, f, n_c, len(met))
            rows = place_weights(omega, e, gamma, f, n_c, len(met))
            scale = [x_len ** vc.candidates[j].n_picks for j in range(n_c)]
            w = torch.stack([torch.stack([rows[p][j] * scale[j] / base if j < n_c else base.new_zeros(())
                                          for j in range(m_max)]) for p in range(len(met) + 1)])
            weights.append(w)
            meet_times.append(np.array([z[0] for z in met]))
            inside_place[r] = sum(1 for z in met if z[1][0] == "inside" and z[0] <= s.t_first)
            max_place = max(max_place, len(met) + 1)
        if n_cv:
            pad = lambda w: torch.cat([w, w[-1:].expand(max_place - w.shape[0], -1)], dim=0)
            weight_t = torch.stack([pad(w) for w in weights])                   # (cv, place, candidate)
        else:
            weight_t = torch.zeros((0, 1, m_max), dtype=dt)

        # C entries of the vehicles with candidates: weight times entry term, per entry and candidate
        is_cv = cv_of[geo.c_veh] >= 0
        idx = np.flatnonzero(is_cv)
        e_cv = cv_of[geo.c_veh[idx]]
        e_step, e_lat, e_k = geo.c_step[idx], geo.c_lat[idx], geo.c_k[idx]
        if idx.size:
            place = np.zeros(idx.size, dtype=np.int64)       # other queues that the path meets before this step
            for r in np.flatnonzero([mt.size > 0 for mt in meet_times]):
                rows = e_cv == r
                place[rows] = np.searchsorted(meet_times[r], grid.time(e_step[rows]), side="left")
            s_back = torch.as_tensor(grid.ks[e_k] * grid.dl / grid.step, dtype=dt).unsqueeze(1)
            back = (grid.x_min + e_lat * grid.dl)[:, None] - (grid.ks[e_k] * grid.dl / grid.step)[:, None] * (
                tau_b[e_cv] - grid.time(e_step)[:, None])
            dist = torch.as_tensor(x_b[e_cv] - back, dtype=dt)
            phi = entry_term(dist, torch.as_tensor(v_in[e_cv], dtype=dt), sig_in_t[e_cv], s_back,
                             cfg.decoder.sigma_pos)
            entry_w = weight_t[torch.as_tensor(e_cv), torch.as_tensor(place)] * phi * torch.as_tensor(
                has_in[e_cv], dtype=dt)
        else:
            entry_w = torch.zeros((0, m_max), dtype=dt)
        if n_cv:
            n_c_of = np.array([len(obs.candidates[i].candidates) for i in cv])
            slot = np.arange(m_max)[None, :] < n_c_of[:, None]
            inside_w = (weight_t[torch.arange(n_cv), torch.as_tensor(inside_place)]
                        * torch.as_tensor(slot & ~has_in, dtype=dt))
        else:
            slot = np.zeros((0, m_max), bool)
            inside_w = weight_t[:, 0]

        # flows, transitions of the length and gantry entries
        q_hist = road.historical_flow(grid.time(np.arange(grid.n_steps)))
        keys, cls = np.unique(np.round(q_hist, 9), return_inverse=True)
        flow = []
        for q in keys:
            _, _, s = flow_states(road, float(q), cfg.decoder.arrival_levels, cfg.decoder.discharge_levels)
            if not (np.all(s > -road.u) and np.all(s <= road.w + 1e-9)):
                raise ValueError("the speed of the back must lie between -u and w for every pair of flow states")
            lower, p_up = length_transition(grid.n_len, grid.dl, grid.step, s)
            upper = np.minimum(lower + 1, grid.n_len - 1)
            ell = np.arange(grid.n_len)[:, None, None]
            n_fl = s.size
            col = np.arange(n_fl).reshape(s.shape)[None]
            flow.append({
                "lower": torch.as_tensor(lower), "upper": torch.as_tensor(upper),
                # positions in the flattened arrays (length, flow state) and (length, k) used by the recursion
                "next_lower": torch.as_tensor((lower * n_fl + col).ravel()),
                "next_upper": torch.as_tensor((upper * n_fl + col).ravel()),
                "ev_lower": torch.as_tensor((ell * grid.ks.size + lower - ell - grid.k_min).ravel()),
                "ev_upper": torch.as_tensor((ell * grid.ks.size + upper - ell - grid.k_min).ravel()),
                "log_lower": torch.as_tensor(np.where(p_up < 1, np.log(np.maximum(1 - p_up, 1e-300)), -BIG), dtype=dt),
                "log_upper": torch.as_tensor(np.where(p_up > 0, np.log(np.maximum(p_up, 1e-300)), -BIG), dtype=dt),
                "growing": torch.as_tensor(s > 0),
            })
        p_a = ar1_matrix(self.arrival_levels, self.ar_coef, self.ar_sd * road.arrival_sd_factor)
        p_d = redraw_matrix(self.redraw, self.level_probs)
        stat = stationary(p_a).clamp_min(1e-300).unsqueeze(1) * self.level_probs.unsqueeze(0)
        log_start = []
        for fl in flow:
            masked = torch.where(fl["growing"], stat, torch.zeros_like(stat))
            total = masked.sum()
            log_start.append(torch.where(fl["growing"], torch.log(masked.clamp_min(1e-300) / total.clamp_min(1e-300)),
                                         torch.full_like(stat, -BIG)) if float(total.detach()) > 0
                             else torch.full_like(stat, -BIG))
        g_entries = None
        if gantry is not None:
            g_entries = self._gantry_entries(grid, gantry)

        shared = {"gamma": gamma, "entry_w": entry_w, "inside_w": inside_w, "sig_out": sig_out_t,
                  "log_pa": torch.log(p_a.clamp_min(1e-300)), "log_pd": torch.log(p_d.clamp_min(1e-300)),
                  "log_start": torch.stack(log_start)}
        return _Problem(record=record, road=road, grid=grid, geo=geo, est=est, cv_of=cv_of, n_cv=n_cv,
                        e_idx=idx, e_cv=e_cv, has_in=has_in, has_out=has_out, slot=slot, tau_out=tau_out, x_out=x_out,
                        v_out=v_out, t_last=t_last, x_last=x_last, flow=flow, flow_cls=cls, gantry=g_entries,
                        shared=shared)

    def _match(self, cand, sig_in, sig_out, rel, queue: QueuePath, series: Series, x_len: float):
        """Match term f_ij of a candidate with a fixed queue (Section S1.1)."""
        dt, d = self.dtype, self.cfg.decoder
        kind, m, _ = rel
        zero = torch.zeros((), dtype=dt)
        if (kind == "back") != cand.has_in:
            return zero
        term = torch.ones((), dtype=dt)
        if kind == "back":
            t_m = queue.t_onset + m * queue.step
            s_back = (queue.lengths[m + 1] - queue.lengths[m]) / queue.step
            back = queue.x0 - queue.lengths[m] - s_back * (cand.tau_b - t_m)
            term = term * entry_term(torch.tensor(cand.x_b - back, dtype=dt), torch.tensor(cand.v_in, dtype=dt),
                                     sig_in, torch.tensor(s_back, dtype=dt), d.sigma_pos)
        if cand.has_out:
            front = float(queue.front(cand.tau_out))
            term = term * exit_term(torch.tensor(cand.x_out - front, dtype=dt), torch.tensor(cand.v_out, dtype=dt),
                                    sig_out, torch.tensor(cand.tau_out - queue.t_release, dtype=dt), queue.w,
                                    d.sigma_pos)
        elif series.x[-1] > float(queue.front(series.t_last)):
            return zero
        return term * x_len ** cand.n_picks

    def _gantry_entries(self, grid: Grid, gantry: GantryArrival):
        """Transitions in which the back passes the gantry while moving upstream, with the log of their factor.

        The factor is the Laplace density of the recorded arrival time around the time at which the back passes the
        gantry, relative to a uniform density over the time span of the observation window.
        """
        lat, k = np.meshgrid(np.arange(grid.n_lat), grid.ks[grid.ks > 0], indexing="ij")
        x_lat = grid.x_min + lat * grid.dl
        passes = (x_lat > gantry.x) & (x_lat - k * grid.dl <= gantry.x)
        lat, k = lat[passes], k[passes]
        rel = (grid.x_min + lat * grid.dl - gantry.x) / (k * grid.dl)
        n = np.arange(grid.n_steps)
        t_pass = grid.time(n)[:, None] + rel[None, :] * grid.step
        log_f = np.log(grid.span_t / (2.0 * gantry.scale)) - np.abs(gantry.t - t_pass) / gantry.scale
        return {"lat": torch.as_tensor(lat), "k": torch.as_tensor(k - grid.k_min),
                "rel": torch.as_tensor(rel, dtype=self.dtype), "log_f": torch.as_tensor(log_f, dtype=self.dtype)}

    # ------------------------------------------------------------------ pairs of position and release time
    def release_times(self, prob: "_Problem") -> Tuple[np.ndarray, np.ndarray]:
        """Evaluated pairs (index of x0, release time), Section S1.3.

        For every x0: a grid over the support of the release time and, for every recorded exit pick upstream of x0,
        the release time at which the pick lies on the front and four more on either side.
        """
        grid, d, road = prob.grid, self.cfg.decoder, prob.road
        t_lo = grid.t_start
        t_hi = min(grid.time(grid.n_onset - 1) + d.duration_max, grid.time(grid.n_steps))
        base = np.arange(t_lo + d.release_spacing, t_hi + 1e-9, d.release_spacing)
        sites, times = [], []
        sig = prob.shared["sig_out"].detach().cpu().numpy()
        norm = d.sigma_pos + prob.v_out * sig
        mult = np.array([-m for m in d.release_refinement[::-1]] + [0.0] + list(d.release_refinement))
        for c, x0 in enumerate(grid.x_cells):
            use = prob.has_out & prob.slot & (prob.x_out < x0)
            center = prob.tau_out[use] - (x0 - prob.x_out[use]) / road.w
            extra = (center[:, None] + mult[None, :] * (norm[use] / road.w)[:, None]).ravel()
            extra = extra[(extra > t_lo) & (extra <= t_hi)]
            tc = np.unique(np.round(np.concatenate([base, extra]), 3))
            sites.append(np.full(tc.size, c))
            times.append(tc)
        return np.concatenate(sites), np.concatenate(times)

    # ------------------------------------------------------------------ recursion, Eqs. (16)-(18)
    def transition_evidence(self, prob: "_Problem", site: np.ndarray, t_rel: np.ndarray, n: int,
                            shared: Optional[Dict[str, torch.Tensor]] = None) -> torch.Tensor:
        """log lambda_n(L -> L') of Eq. (16) for a batch of pairs (x0, t_c).

        The result has the shape (pairs, lengths, k), where L' = L + k * length_step and k runs over ``grid.ks``.
        Inadmissible transitions hold a large negative number.
        """
        return _PairBatch(self, prob, site, t_rel, shared).evidence(n)

    def recursion(self, prob: "_Problem", site: np.ndarray, t_rel: np.ndarray, mode: str = "sum",
                  shared: Optional[Dict[str, torch.Tensor]] = None, trace: bool = False):
        """log Gamma(t_n, x0, t_c) for a batch of pairs and every onset step, by one pass from the last step.

        With ``mode="max"`` the sums are replaced by maxima. With ``trace`` (one pair only) the choices of every
        step are returned as well, from which the most probable sequence of states is read.
        """
        dt = self.dtype
        sh = prob.shared if shared is None else shared
        grid, road, d = prob.grid, prob.road, self.cfg.decoder
        batch = _PairBatch(self, prob, site, t_rel, sh)
        n_p, n_len, n_k = site.size, grid.n_len, grid.ks.size
        n_a, n_d = len(d.arrival_levels), len(d.discharge_levels)
        step, dl, w = grid.step, grid.dl, road.w
        lengths = torch.arange(n_len, dtype=dt) * dl
        n_top = int(np.ceil((float(np.max(t_rel)) + (n_len - 1) * dl / w - grid.t_start) / step)) + 1
        n_top = int(min(max(n_top, 1), grid.n_steps))
        beta = torch.zeros((n_p, n_len, n_a, n_d), dtype=dt)          # log beta; one after the last step
        out = torch.full((n_p, grid.n_onset), -BIG, dtype=dt)
        log_pa, log_pd = sh["log_pa"], sh["log_pd"]
        p_a, p_d = torch.exp(log_pa), torch.exp(log_pd)
        choices = [] if trace else None
        for n in range(n_top - 1, -1, -1):
            lam = batch.evidence(n)
            f0 = batch.front_offset(n)
            fl = prob.flow[prob.flow_cls[n]]
            # flow states of the next step
            if mode == "sum":
                top = beta.amax(dim=(2, 3), keepdim=True)
                mixed = torch.einsum("plxy,ax,dy->plad", torch.exp(beta - top), p_a, p_d)
                mixed = torch.log(mixed.clamp_min(1e-300)) + top
                pick_flow = None
            else:
                cand = beta.unsqueeze(2).unsqueeze(3) + log_pa.view(1, 1, n_a, 1, n_a, 1) + log_pd.view(
                    1, 1, 1, n_d, 1, n_d)
                mixed, pick_flow = cand.reshape(n_p, n_len, n_a, n_d, n_a * n_d).max(dim=4)
            # the two lengths that enclose the length after the step
            flat = mixed.reshape(n_p, n_len * n_a * n_d)
            lam_flat = lam.reshape(n_p, n_len * n_k)

            def side(next_idx, ev_idx, log_p):
                nxt = flat.index_select(1, next_idx)
                ev = lam_flat.index_select(1, ev_idx)
                return (log_p.reshape(1, -1) + ev + nxt).view(n_p, n_len, n_a, n_d)

            lo = side(fl["next_lower"], fl["ev_lower"], fl["log_lower"])
            hi = side(fl["next_upper"], fl["ev_upper"], fl["log_upper"])
            new = torch.logaddexp(lo, hi) if mode == "sum" else torch.maximum(lo, hi)
            # a queue that has ended carries no further evidence
            ended = (f0.unsqueeze(1) >= -1e-9) & (lengths.unsqueeze(0) <= f0.unsqueeze(1) + 1e-9)
            beta = torch.where(ended.view(n_p, n_len, 1, 1), torch.zeros_like(new), new)
            beta = torch.clamp(beta, min=-BIG)
            if trace:
                choices.append((n, (hi > lo)[0].clone(), pick_flow[0].clone(), beta[0, 0].clone()))
            if n < grid.n_onset:                                      # Eq. (18)
                start = sh["log_start"][prob.flow_cls[n]].unsqueeze(0) + beta[:, 0]
                val = torch.logsumexp(start, dim=(1, 2)) if mode == "sum" else start.amax(dim=(1, 2))
                open_ = torch.as_tensor(grid.time(n) < t_rel)
                out[:, n] = torch.where(open_, val, torch.full_like(val, -BIG))
        if trace:
            return out, choices
        return out

    # ------------------------------------------------------------------ Eqs. (19) and (20)
    def pairs_per_batch(self, grid: Grid, mode: str = "sum", graph_steps: int = 0) -> int:
        """Number of pairs (x0, t_c) of one batch, so that its arrays stay within ``memory_budget``.

        ``graph_steps`` is the number of steps whose arrays are kept for the gradient (zero without a gradient).
        """
        d = self.cfg.decoder
        n_flow = len(d.arrival_levels) * len(d.discharge_levels)
        per_pair = 8.0 * grid.n_len * n_flow * (n_flow if mode == "max" else 8)
        if graph_steps:
            per_pair = 8.0 * grid.n_len * n_flow * 16 * graph_steps
        return int(max(1, min(4096, d.memory_budget // per_pair)))

    def all_pairs(self, prob: "_Problem", site, t_rel, mode="sum", max_pairs: Optional[int] = None, shared=None):
        """log Gamma of all pairs, computed in batches of pairs with similar release times."""
        if max_pairs is None:
            max_pairs = self.pairs_per_batch(prob.grid, mode)
        order = np.argsort(t_rel, kind="stable")
        full = torch.empty((site.size, prob.grid.n_onset), dtype=self.dtype)
        for a in range(0, site.size, max_pairs):
            idx = order[a:a + max_pairs]
            full[torch.as_tensor(idx)] = self.recursion(prob, site[idx], t_rel[idx], mode, shared)
        return full

    def _release_weights(self, prob: "_Problem", site, t_rel):
        """log f_D for every pair and onset step, and log of the prior quantities on the step grid."""
        grid, est = prob.grid, prob.est
        onset = grid.time(np.arange(grid.n_onset))
        log_w = np.full((site.size, grid.n_onset), -BIG)
        for c in range(grid.n_x):
            rows = np.flatnonzero(site == c)
            mass = est.release_mass(onset, t_rel[rows])                        # (onset, releases)
            log_w[rows] = np.where(mass.T > 0, np.log(np.maximum(mass.T, 1e-300)), -BIG)
        return torch.as_tensor(log_w, dtype=self.dtype)

    def _priors(self, prob: "_Problem"):
        grid, est, rec = prob.grid, prob.est, prob.record
        occ_edges = grid.time(np.arange(grid.n_occ + 1))
        log = lambda z: torch.as_tensor(np.log(np.maximum(z, 1e-300)), dtype=self.dtype)
        return (log(est.time_prior(rec.t_rep, occ_edges)), log(est.position_prior(rec.x_rep, grid.x_edges)),
                log(est.lag_pmf(grid.step, self.cfg.decoder.lag_max)))

    def assemble(self, prob: "_Problem", site, t_rel, log_gamma: torch.Tensor, mode: str = "sum"):
        """Sum over the release time, Eq. (19), and posterior over the cells, Eq. (20)."""
        grid, est, dt = prob.grid, prob.est, self.dtype
        log_w = self._release_weights(prob, site, t_rel)
        reduce = torch.logsumexp if mode == "sum" else (lambda z, dim: z.amax(dim=dim))
        site_t = torch.as_tensor(site)
        lam = []
        for c in range(grid.n_x):
            rows = torch.nonzero(site_t == c).squeeze(1)
            lam.append(reduce(log_w[rows] + log_gamma[rows], dim=0))
        with_queue = torch.stack(lam, dim=1) + float(np.log1p(-est.p_no_queue))        # (onset, x)
        log_pi0 = float(np.log(est.p_no_queue))
        if mode == "sum":
            log_lam = torch.logaddexp(with_queue, torch.full_like(with_queue, log_pi0))
        else:
            log_lam = with_queue
        lp_t, lp_x, lp_lag = self._priors(prob)
        n_lag = lp_lag.shape[0]
        pad = torch.full((max(grid.n_occ + n_lag - 1 - log_lam.shape[0], 0), grid.n_x), -BIG, dtype=dt)
        ext = torch.cat([log_lam, pad], dim=0)
        win = ext.unfold(0, n_lag, 1)[:grid.n_occ]                                    # (occ, x, lag)
        by_step = torch.logsumexp(win + lp_lag.view(1, 1, -1), dim=2) + lp_t.view(-1, 1) + lp_x.view(1, -1)
        cells = torch.logsumexp(by_step.view(grid.n_t, grid.per_cell, grid.n_x), dim=1)
        total = torch.logsumexp(cells.reshape(-1), dim=0)
        prior = (np.exp(lp_t.numpy()).reshape(grid.n_t, grid.per_cell).sum(axis=1)[:, None]
                 * np.exp(lp_x.numpy())[None, :])
        return cells - total, prior, float(np.exp(log_pi0 - float(total.detach()))), log_lam

    def decode(self, record: Record, road: Road, obs: Observations, est: Estimates,
               others: Sequence[QueuePath] = (), gantry: Optional[GantryArrival] = None,
               max_pairs: Optional[int] = None, geometry: Optional[Geometry] = None) -> Decoded:
        """Posterior of the occurrence time and the crash position of one record (Algorithm 1)."""
        prob = self.prepare(record, road, obs, est, others, gantry, geometry)
        site, t_rel = self.release_times(prob)
        log_gamma = self.all_pairs(prob, site, t_rel, "sum", max_pairs)
        log_post, prior, p_none, log_lam = self.assemble(prob, site, t_rel, log_gamma)
        return Decoded(prob.grid, log_post, prior, p_none, log_lam)

    # ------------------------------------------------------------------ most probable queue (Section S1.1)
    def most_probable_queue(self, record: Record, road: Road, obs: Observations, est: Estimates,
                            others: Sequence[QueuePath] = (), gantry: Optional[GantryArrival] = None,
                            max_pairs: Optional[int] = None, geometry: Optional[Geometry] = None) -> Optional[QueuePath]:
        """Onset, release and sequence of queue states with the highest posterior probability, or ``None``.

        The same recursion with the sums of Eqs. (17)-(19) replaced by maxima. The prior of an onset sums the
        occurrence times and lags that give it. ``None`` is returned if the state without a queue is the more
        probable one (``no_queue_rule`` selects how this is decided).
        """
        with torch.no_grad():
            prob = self.prepare(record, road, obs, est, others, gantry, geometry)
            grid, dt = prob.grid, self.dtype
            site, t_rel = self.release_times(prob)
            log_gamma = self.all_pairs(prob, site, t_rel, "max", max_pairs)
            log_w = self._release_weights(prob, site, t_rel)
            lp_t, lp_x, lp_lag = self._priors(prob)
            n_lag = lp_lag.shape[0]
            onset_prior = torch.full((grid.n_onset,), -BIG, dtype=dt)
            for k in range(n_lag):
                seg = lp_t[:max(min(grid.n_occ, grid.n_onset - k), 0)] + lp_lag[k]
                onset_prior[k:k + seg.shape[0]] = torch.logaddexp(onset_prior[k:k + seg.shape[0]], seg)
            score = (log_w + log_gamma + onset_prior.unsqueeze(0) + lp_x[torch.as_tensor(site)].unsqueeze(1)
                     + float(np.log1p(-est.p_no_queue)))
            best = int(torch.argmax(score))
            pair, n_on = divmod(best, grid.n_onset)
            if self.cfg.decoder.no_queue_rule == "max":
                if float(score.reshape(-1)[best]) <= float(np.log(est.p_no_queue)):
                    return None
            else:
                gam = self.all_pairs(prob, site, t_rel, "sum", max_pairs)
                if self.assemble(prob, site, t_rel, gam)[2] > 0.5:
                    return None
            one_site, one_rel = site[pair:pair + 1], t_rel[pair:pair + 1]
            _, choices = self.recursion(prob, one_site, one_rel, "max", trace=True)
            by_step = {n: (up, flow, beta0) for n, up, flow, beta0 in choices}
            n_d = len(self.cfg.decoder.discharge_levels)
            start = prob.shared["log_start"][prob.flow_cls[n_on]]
            a, dd = divmod(int(torch.argmax(start + by_step[n_on][2])), n_d)
            ell, lengths = 0, [0.0]
            w = road.w
            for n in range(n_on, max(by_step) + 1):
                up, flow, _ = by_step[n]
                fl = prob.flow[prob.flow_cls[n]]
                nxt = int(fl["upper"][ell, a, dd]) if bool(up[ell, a, dd]) else int(fl["lower"][ell, a, dd])
                a, dd = divmod(int(flow[nxt, a, dd]), n_d)
                ell = nxt
                lengths.append(ell * grid.dl)
                f0 = w * (grid.time(n + 1) - float(one_rel[0]))
                if f0 >= 0 and ell * grid.dl <= f0 + 1e-9:
                    break
            if max(lengths) <= 0.0:                       # a queue that never has a length is no queue
                return None
            return QueuePath(float(grid.x_cells[one_site[0]]), float(grid.time(n_on)), float(one_rel[0]), grid.step,
                             np.asarray(lengths), w)


class _PairBatch:
    """Evidence of the transitions for a batch of pairs (x0, t_c)."""

    def __init__(self, decoder: "ShockwaveDecoder", prob: "_Problem", site: np.ndarray, t_rel: np.ndarray,
                 shared: Optional[Dict[str, torch.Tensor]] = None):
        dt = decoder.dtype
        self.prob, self.dt = prob, dt
        self.sh = sh = prob.shared if shared is None else shared
        grid, geo, road, d = prob.grid, prob.geo, prob.road, decoder.cfg.decoder
        self.grid, self.geo = grid, geo
        self.n_p = n_p = site.size
        self.step, self.dl, self.w = grid.step, grid.dl, road.w
        self.x0 = torch.as_tensor(grid.x_cells[site], dtype=dt)
        self.j0 = torch.as_tensor(grid.site[site])
        self.ar_p = torch.arange(n_p)
        self.lat_of_len = self.j0.unsqueeze(1) - torch.arange(grid.n_len).unsqueeze(0)       # (pairs, lengths)
        closing = torch.as_tensor(self.w * self.step - grid.ks * self.dl, dtype=dt)          # by k
        self.closing = torch.where(closing > 1e-9, closing, torch.full_like(closing, 1e-300))
        self.gamma = sh["gamma"]
        self.log_gamma = torch.log(self.gamma)
        self.f_base = torch.as_tensor(self.w * (grid.t_start - t_rel), dtype=dt)
        self.lat_all = torch.arange(grid.n_lat)
        self.ks_t = torch.as_tensor(grid.ks, dtype=dt)
        self.keep = torch.ones((grid.n_len, grid.ks.size), dtype=dt)
        self.keep[0, int(-grid.k_min)] = 0.0                  # a transition 0 -> 0 carries no evidence
        tc = torch.as_tensor(t_rel, dtype=dt)
        if prob.n_cv:                                         # exit terms of every candidate for every pair
            tau = torch.as_tensor(prob.tau_out, dtype=dt).unsqueeze(0)
            since = tau - tc.view(-1, 1, 1)
            front = self.x0.view(-1, 1, 1) - self.w * torch.clamp(since, min=0.0)
            phi_out = exit_term(torch.as_tensor(prob.x_out, dtype=dt).unsqueeze(0) - front,
                                torch.as_tensor(prob.v_out, dtype=dt).unsqueeze(0), sh["sig_out"].unsqueeze(0),
                                since, self.w, d.sigma_pos)
            front_last = self.x0.view(-1, 1) - self.w * torch.clamp(
                torch.as_tensor(prob.t_last, dtype=dt).unsqueeze(0) - tc.view(-1, 1), min=0.0)
            behind = (torch.as_tensor(prob.x_last, dtype=dt).unsqueeze(0) <= front_last).to(dt).unsqueeze(2)
            self.phi_out = torch.where(torch.as_tensor(prob.has_out).unsqueeze(0), phi_out,
                                       behind.expand_as(phi_out))
            self.ratio_inside = self.gamma + (1 - self.gamma) * (sh["inside_w"].unsqueeze(0) * self.phi_out).sum(dim=2)
        self.e_off = np.searchsorted(geo.c_step[prob.e_idx], np.arange(grid.n_steps + 1))
        self.c0 = np.flatnonzero(prob.cv_of[geo.c_veh] < 0)
        self.c0_off = np.searchsorted(geo.c_step[self.c0], np.arange(grid.n_steps + 1))
        self.first: Dict[int, List[int]] = {}
        for v, n in enumerate(geo.first_step):
            if n >= 0:
                self.first.setdefault(int(n), []).append(v)

    def front_offset(self, n: int) -> torch.Tensor:
        """Distance of the front upstream of x0 at the start of step n; negative before the release."""
        return self.f_base + self.w * self.step * n

    def evidence(self, n: int) -> torch.Tensor:
        prob, geo, grid, sh, dt = self.prob, self.geo, self.grid, self.sh, self.dt
        n_p, step, dl, w = self.n_p, self.step, self.dl, self.w
        gamma, log_gamma, ar_p, j0, x0 = self.gamma, self.log_gamma, self.ar_p, self.j0, self.x0
        f0 = self.front_offset(n)
        late = bool((f0 > -w * step - 1e-9).any())            # some pair is released before the end of the step
        lam = torch.zeros((n_p, grid.n_lat, grid.ks.size), dtype=dt)

        def until(lat_e, k_e):
            """Relative time within the step at which the queue of each pair ends (large if it does not)."""
            length_e = (j0.unsqueeze(1) - lat_e.unsqueeze(0)).to(dt) * dl
            return (length_e - f0.unsqueeze(1)) / self.closing[k_e].unsqueeze(0)

        def put(lat_e, k_e, val):
            lam.index_put_((ar_p.unsqueeze(1), lat_e.unsqueeze(0), k_e.unsqueeze(0)), val, accumulate=True)

        # vehicles without candidates that the back meets: each counts gamma
        sl = self.c0[self.c0_off[n]:self.c0_off[n + 1]]
        if sl.size:
            lat_e, k_e = torch.as_tensor(geo.c_lat[sl]), torch.as_tensor(geo.c_k[sl])
            val = log_gamma.expand(n_p, sl.size)
            if late:
                val = val * (torch.as_tensor(geo.c_cross[sl], dtype=dt).unsqueeze(0) <= until(lat_e, k_e))
            put(lat_e, k_e, val)
        # vehicles with candidates that the back meets, Eq. (13)
        a, b = self.e_off[n], self.e_off[n + 1]
        if b > a:
            rows = prob.e_idx[a:b]
            lat_e, k_e = torch.as_tensor(geo.c_lat[rows]), torch.as_tensor(geo.c_k[rows])
            cv_e = torch.as_tensor(prob.e_cv[a:b])
            fit = (sh["entry_w"][a:b].unsqueeze(0) * self.phi_out[:, cv_e, :]).sum(dim=2)
            val = torch.log(gamma + (1 - gamma) * fit)
            if late:
                val = val * (torch.as_tensor(geo.c_cross[rows], dtype=dt).unsqueeze(0) <= until(lat_e, k_e))
            put(lat_e, k_e, val)
        # vehicles whose first data point lies between the back and the front, Eq. (14)
        for v in self.first.get(n, ()):
            rel, pos = float(geo.first_rel[v]), float(geo.first_pos[v])
            back = (grid.x_min + self.lat_all.to(dt) * dl).unsqueeze(1) - self.ks_t.unsqueeze(0) * dl * rel
            inside = (back <= pos).unsqueeze(0)                                              # (1, lattice, k)
            front_ok = pos <= x0 - torch.clamp(f0 + w * step * rel, min=0.0)                 # (pairs,)
            if not bool(front_ok.any()) or not bool(inside.any()):
                continue
            cond = inside & front_ok.view(-1, 1, 1)
            if late:
                length_all = (j0.view(-1, 1, 1) - self.lat_all.view(1, -1, 1)).to(dt) * dl
                cond = cond & (rel < (length_all - f0.view(-1, 1, 1)) / self.closing.view(1, 1, -1))
            r = prob.cv_of[v]
            val = torch.log(self.ratio_inside[:, r]) if r >= 0 else log_gamma.expand(n_p)
            lam = lam + cond.to(dt) * val.view(-1, 1, 1)
        # arrival of the queue at a gantry (Section S1.6)
        if prob.gantry is not None:
            g = prob.gantry
            val = g["log_f"][n].unsqueeze(0).expand(n_p, -1)
            if late:
                val = val * (g["rel"].unsqueeze(0) <= until(g["lat"], g["k"]))
            lam.index_put_((ar_p.unsqueeze(1), g["lat"].unsqueeze(0), g["k"].unsqueeze(0)), val, accumulate=True)
        # the back cannot pass a vehicle that is inside the queue
        if geo.i_off[n + 1] > geo.i_off[n]:
            sl = slice(geo.i_off[n], geo.i_off[n + 1])
            lat_e, k_e = torch.as_tensor(geo.i_lat[sl]), torch.as_tensor(geo.i_k[sl])
            start = torch.as_tensor(geo.i_start[sl], dtype=dt).unsqueeze(0)
            front_s = x0.unsqueeze(1) - torch.clamp(f0.unsqueeze(1) + w * step * start, min=0.0)
            bad = torch.as_tensor(geo.i_pos[sl], dtype=dt).unsqueeze(0) <= front_s
            if late:
                end = until(lat_e, k_e)
                bad = bad & (torch.as_tensor(geo.i_cross[sl], dtype=dt).unsqueeze(0) < end) & (start < end)
            lam.index_put_((ar_p.unsqueeze(1), lat_e.unsqueeze(0), k_e.unsqueeze(0)), bad.to(dt) * (-BIG),
                           accumulate=True)
        lam = lam.gather(1, self.lat_of_len.unsqueeze(2).expand(n_p, grid.n_len, grid.ks.size))  # by length and k
        return lam * self.keep


@dataclass
class _Problem:
    record: Record
    road: Road
    grid: Grid
    geo: Geometry
    est: Estimates
    cv_of: np.ndarray
    n_cv: int
    e_idx: np.ndarray
    e_cv: np.ndarray
    has_in: np.ndarray
    has_out: np.ndarray
    slot: np.ndarray
    tau_out: np.ndarray
    x_out: np.ndarray
    v_out: np.ndarray
    t_last: np.ndarray
    x_last: np.ndarray
    flow: list
    flow_cls: np.ndarray
    gantry: Optional[dict]
    shared: Dict[str, torch.Tensor]
