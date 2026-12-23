"""Passage decoding (Sections 3.3.3 and S1.2).

A passage (a, b) with 0 <= a < b <= K means that the vehicle is in a queue during the seconds a, ..., b - 1
(0-based). Its entry is recorded unless a = 0 and its exit, at second b, unless b = K. A passage sequence holds at
most M passages in the order of time, separated by at least one second outside a queue.

Two computations are provided. The chain recursion with 2M + 1 ordered states gives the normalizing sum of Eq. (7),
the constrained sum of Eq. (21) and the most probable passages for whole batches. The passage table lists the
passages with a finite score, which start and end in B_i, and gives the candidate passages, their weights and their
picks exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from .config import EncoderConfig
from .trajectory import Series

BIG = 1e30          # stands for an infinite penalty; keeps gradients finite
FREE, INSIDE, OUTSIDE = 0, 1, 2


# --------------------------------------------------------------------------------------------- chain recursion
def log_partition(xi, eta_in, eta_out, lengths, max_passages: int, constraint=None) -> torch.Tensor:
    """log of the sum over passage sequences of exp U(Y), Eq. (7), for a padded batch.

    ``xi``, ``eta_in`` and ``eta_out`` have the shape (batch, K). ``constraint`` (batch, K) restricts single
    seconds to INSIDE or OUTSIDE a passage; FREE seconds are unrestricted. The sum without a constraint is the
    normalizing sum; U of the empty sequence is zero.
    """
    eta_in = torch.clamp(eta_in, min=-BIG)
    eta_out = torch.clamp(eta_out, min=-BIG)
    b, k = xi.shape
    n_states = 2 * max_passages + 1
    even = torch.arange(n_states, device=xi.device) % 2 == 0
    neg = xi.new_full((b, 1), -BIG)

    def restrict(alpha, col):
        if constraint is None:
            return alpha
        c = constraint[:, col].unsqueeze(1)
        alpha = torch.where((c == INSIDE) & even, -BIG * torch.ones_like(alpha), alpha)
        return torch.where((c == OUTSIDE) & ~even, -BIG * torch.ones_like(alpha), alpha)

    alpha = xi.new_full((b, n_states), -BIG)
    alpha[:, 0] = 0.0
    alpha[:, 1] = xi[:, 0]
    alpha = restrict(alpha, 0)
    for col in range(1, k):
        prev = torch.cat([neg, alpha[:, :-1]], dim=1)                  # state s - 1
        to_out = torch.logaddexp(alpha, prev + eta_out[:, col:col + 1])
        to_in = xi[:, col:col + 1] + torch.logaddexp(alpha, prev + eta_in[:, col:col + 1])
        new = restrict(torch.where(even, to_out, to_in), col)
        alpha = torch.where((col < lengths).unsqueeze(1), new, alpha)
    return torch.logsumexp(alpha, dim=1)


def most_probable_passages(xi, eta_in, eta_out, max_passages: int) -> List[Tuple[int, int]]:
    """Passage sequence with the highest score for one series (1-D arrays), by the same chain with maxima."""
    xi = np.asarray(xi, dtype=float)
    eta_in = np.maximum(np.asarray(eta_in, dtype=float), -BIG)
    eta_out = np.maximum(np.asarray(eta_out, dtype=float), -BIG)
    k = xi.size
    n_states = 2 * max_passages + 1
    even = np.arange(n_states) % 2 == 0
    alpha = np.full(n_states, -BIG)
    alpha[0], alpha[1] = 0.0, xi[0]
    moved = np.zeros((k, n_states), dtype=bool)
    for col in range(1, k):
        prev = np.concatenate(([-BIG], alpha[:-1]))
        step = prev + np.where(even, eta_out[col], eta_in[col])
        moved[col] = step > alpha
        alpha = np.maximum(alpha, step) + np.where(even, 0.0, xi[col])
    s = int(np.argmax(alpha))
    out, end = [], k
    for col in range(k - 1, -1, -1):
        if s % 2 == 1 and (col == 0 or moved[col, s]):
            out.append((col, end))
        if col > 0 and moved[col, s]:
            if s % 2 == 0:
                end = col
            s -= 1
    return out[::-1]


def passage_constraint(n_seconds: int, labeled: Sequence[Tuple[int, int]], masked: Optional[np.ndarray] = None):
    """Per-second restriction that defines the set Y* of Eq. (21).

    The sequences of Y* contain the labeled passages and place any other passage only in masked seconds.
    """
    c = np.full(n_seconds, OUTSIDE, dtype=np.int64)
    if masked is not None:
        c[np.asarray(masked, dtype=bool)] = FREE
    for a, b in labeled:
        c[a:b] = INSIDE
        if a > 0:
            c[a - 1] = OUTSIDE
        if b < n_seconds:
            c[b] = OUTSIDE
    return c


def passage_loss(xi, eta_in, eta_out, lengths, constraint, max_passages: int) -> torch.Tensor:
    """L_pas of Eq. (21) for every series of a padded batch."""
    free = log_partition(xi, eta_in, eta_out, lengths, max_passages)
    held = log_partition(xi, eta_in, eta_out, lengths, max_passages, constraint)
    return free - held


# --------------------------------------------------------------------------------------------- passage table
@dataclass
class PassageTable:
    """Passages of one series with a finite score.

    ``entries`` and ``exits`` are sorted seconds; ``score[i, j]`` is U of the passage (entries[i], exits[j]) and
    ``valid[i, j]`` marks entries[i] < exits[j].
    """

    n_seconds: int
    entries: np.ndarray
    exits: np.ndarray
    score: torch.Tensor
    valid: np.ndarray

    @classmethod
    def build(cls, xi, eta_in, eta_out) -> "PassageTable":
        k = int(xi.shape[0])
        fin_in = torch.isfinite(eta_in).detach().cpu().numpy() & (eta_in.detach().cpu().numpy() > -BIG / 2)
        fin_out = torch.isfinite(eta_out).detach().cpu().numpy() & (eta_out.detach().cpu().numpy() > -BIG / 2)
        entries = np.concatenate(([0], np.flatnonzero(fin_in[1:]) + 1)).astype(np.int64)
        exits = np.concatenate((np.flatnonzero(fin_out[1:]) + 1, [k])).astype(np.int64)
        cs = torch.cat([xi.new_zeros(1), torch.cumsum(xi, dim=0)])
        zero = xi.new_zeros(1)
        e_in = torch.cat([zero, eta_in[entries[1:]]])                   # no entry score for a = 0
        e_out = torch.cat([eta_out[exits[:-1]], zero])                  # no exit score for b = K
        score = (cs[exits].unsqueeze(0) - cs[entries].unsqueeze(1)) + e_in.unsqueeze(1) + e_out.unsqueeze(0)
        valid = entries[:, None] < exits[None, :]
        return cls(k, entries, exits, score, valid)

    # ------------------------------------------------------------------ sums over passage sequences
    def _log_valid(self, mask: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.where(mask & self.valid, 0.0, -BIG), dtype=self.score.dtype,
                               device=self.score.device)

    def _before(self) -> np.ndarray:
        """For every entry, the number of exits that leave at least one second outside before it."""
        return np.searchsorted(self.exits, self.entries - 1, side="right")

    def log_partition(self, max_passages: int) -> torch.Tensor:
        """Same normalizing sum as the chain recursion, from the table."""
        total = [self.score.new_zeros(())]
        cum = None
        before = torch.as_tensor(self._before(), device=self.score.device)
        base = self.score + self._log_valid(np.ones_like(self.valid))
        for m in range(max_passages):
            if m == 0:
                w = torch.logsumexp(base, dim=0)
            else:
                pre = torch.cat([cum.new_full((1,), -BIG), cum])[before]
                w = torch.logsumexp(base + pre.unsqueeze(1), dim=0)
            cum = torch.logcumsumexp(w, dim=0)
            total.append(torch.logsumexp(w, dim=0))
        return torch.logsumexp(torch.stack(total), dim=0)

    def assignment(self, candidates: Sequence[Tuple[int, int]]) -> np.ndarray:
        """Candidate with which each passage shares the most seconds (-1 if it shares none).

        A tie goes to the earlier candidate.
        """
        a = self.entries[:, None]
        b = self.exits[None, :]
        best = np.full(self.valid.shape, -1, dtype=np.int64)
        most = np.zeros(self.valid.shape, dtype=np.int64)
        for j, (ca, cb) in enumerate(candidates):
            shared = np.clip(np.minimum(b, cb) - np.maximum(a, ca), 0, None)
            take = shared > most
            best[take], most[take] = j, shared[take]
        return best

    def set_weights(self, candidates: Sequence[Tuple[int, int]], max_passages: int) -> torch.Tensor:
        """log pi^J for every set J of candidates, indexed by the bit mask of J.

        pi^J is the probability of the passage sequences whose passages are assigned to exactly the candidates in J.
        """
        n_c = len(candidates)
        n_sets = 1 << n_c
        assign = self.assignment(candidates)
        groups = [(0, self._log_valid(assign == -1))] + [(1 << j, self._log_valid(assign == j)) for j in range(n_c)]
        before = torch.as_tensor(self._before(), device=self.score.device)
        neg = self.score.new_full((1,), -BIG)
        total = [[self.score.new_zeros(())] if s == 0 else [] for s in range(n_sets)]
        cum = [None] * n_sets
        for m in range(max_passages):
            w = [[] for _ in range(n_sets)]
            for s_old in range(n_sets):
                if m == 0 and s_old != 0:
                    continue
                if m > 0 and cum[s_old] is None:
                    continue
                pre = 0.0 if m == 0 else torch.cat([neg, cum[s_old]])[before].unsqueeze(1)
                for bit, log_mask in groups:
                    w[s_old | bit].append(torch.logsumexp(self.score + log_mask + pre, dim=0))
            cum = [None] * n_sets
            for s in range(n_sets):
                if w[s]:
                    ws = torch.logsumexp(torch.stack(w[s]), dim=0)
                    cum[s] = torch.logcumsumexp(ws, dim=0)
                    total[s].append(torch.logsumexp(ws, dim=0))
        log_w = torch.stack([torch.logsumexp(torch.stack(t), dim=0) if t else self.score.new_tensor(-BIG)
                             for t in total])
        return log_w - torch.logsumexp(log_w, dim=0)

    def passage_probability(self, max_passages: int) -> torch.Tensor:
        """log of the probability that the sequence contains each passage of the table."""
        base = self.score + self._log_valid(np.ones_like(self.valid))
        before = torch.as_tensor(self._before(), device=self.score.device)
        # exits[j] must leave one second outside before a later entry: entries >= exits[j] + 1
        after = torch.as_tensor(np.searchsorted(self.entries, self.exits + 1, side="left"), device=self.score.device)
        neg = self.score.new_full((1,), -BIG)
        zero_e = self.score.new_zeros(self.entries.size)
        zero_x = self.score.new_zeros(self.exits.size)
        pre, suf = [zero_e], [zero_x]              # sequences of j passages before an entry / after an exit
        cum_pre, cum_suf = None, None
        for m in range(1, max_passages):
            w = torch.logsumexp(base + pre[-1].unsqueeze(1), dim=0)                 # by exit
            cum_pre = torch.logcumsumexp(w, dim=0)
            pre.append(torch.cat([neg, cum_pre])[before])
            v = torch.logsumexp(base + suf[-1].unsqueeze(0), dim=1)                 # by entry
            cum_suf = torch.flip(torch.logcumsumexp(torch.flip(v, [0]), dim=0), [0])
            suf.append(torch.cat([cum_suf, neg])[after])
        terms = []
        for j in range(max_passages):
            for r in range(max_passages - j):
                terms.append(pre[j].unsqueeze(1) + suf[r].unsqueeze(0))
        around = torch.logsumexp(torch.stack(terms), dim=0)
        return base + around - self.log_partition(max_passages)

    def best_passage(self, exclude: Sequence[Tuple[int, int]] = ()) -> Optional[Tuple[int, int]]:
        """Most probable single passage that shares no second with the passages in ``exclude``."""
        ok = self.valid.copy()
        a = self.entries[:, None]
        b = self.exits[None, :]
        for ca, cb in exclude:
            ok &= (b <= ca) | (a >= cb)
        if not ok.any():
            return None
        s = torch.where(torch.as_tensor(ok, device=self.score.device), self.score.detach(),
                        self.score.new_tensor(-np.inf))
        i, j = divmod(int(torch.argmax(s)), s.shape[1])
        return int(self.entries[i]), int(self.exits[j])


# --------------------------------------------------------------------------------------------- candidates and picks
@dataclass
class Candidate:
    """One candidate passage with its picks (Sections 3.3.3 and A.3)."""

    a: int                               # first second in the queue
    b: int                               # exit second (K if the series ends inside)
    has_in: bool                         # o_in
    has_out: bool                        # o_out
    k_in: int = -1                       # second of the entry pick
    k_out: int = -1                      # second of the exit pick
    tau_in: float = np.nan
    x_in: float = np.nan
    tau_b: float = np.nan                # crossing point that represents the entry
    x_b: float = np.nan
    v_in: float = np.nan
    tau_out: float = np.nan
    x_out: float = np.nan
    v_out: float = np.nan
    gap_in: float = 0.0
    gap_out: float = 0.0
    spread_in: Optional[torch.Tensor] = None     # mean |t - tau| under chi, before the factor lambda_sigma
    spread_out: Optional[torch.Tensor] = None
    shift: float = np.nan                # tau_b - tau_in found from the speeds (NaN if the median shift is used)

    @property
    def n_picks(self) -> int:
        return int(self.has_in) + int(self.has_out)


@dataclass
class VehicleCandidates:
    """Candidates of one vehicle and the weights of their sets."""

    candidates: List[Candidate] = field(default_factory=list)
    log_weights: Optional[torch.Tensor] = None       # log pi^J by bit mask; [0.] without candidates


def crossing_point(series: Series, cand: Candidate, cfg: EncoderConfig, median_shift: float) -> None:
    """Crossing point of Eq. (A.2) from the entry pick; fills tau_b, x_b and v_in of the candidate."""
    k = cand.k_in
    t_in, x_in = series.t0 + k, float(series.x[k])
    v_in = series.mean_speed(k - int(cfg.speed_avg) + 1, k)
    cand.tau_in, cand.x_in, cand.v_in = t_in, x_in, v_in
    last = min(series.n_seconds - 1, k + int(cfg.slow_search))
    after = np.flatnonzero(series.has[k + 1:last + 1] & (series.v[k + 1:last + 1] < cfg.v_slow))
    shift = np.nan
    if after.size:
        ks = k + 1 + int(after[0])
        t_s, x_s = series.t0 + ks, float(series.x[ks])
        v_q = series.mean_speed(ks, ks + int(cfg.speed_avg) - 1)
        if v_in - v_q >= cfg.min_speed_diff:
            tau_b = t_in + (x_s - x_in - v_q * (t_s - t_in)) / (v_in - v_q)
            shift = float(np.clip(tau_b, t_in, t_s) - t_in)
    cand.shift = shift
    used = median_shift if np.isnan(shift) else shift
    cand.tau_b = t_in + used
    cand.x_b = x_in + v_in * used


def vehicle_candidates(series: Series, xi, eta_in, eta_out, cfg: EncoderConfig, median_shift: float = 0.0,
                       fixed: Optional[VehicleCandidates] = None) -> VehicleCandidates:
    """Candidate passages of one vehicle with their weights and picks.

    The first candidate is the most probable single passage and each further one the most probable passage that is
    disjoint from those before it; they are numbered in the order of time. With ``fixed``, the passages and the pick
    seconds of an earlier call are kept and only the weights and the spreads are computed again, as in the second
    training stage.
    """
    m = cfg.max_passages
    table = PassageTable.build(xi, eta_in, eta_out)
    if fixed is not None:
        spans = [(c.a, c.b) for c in fixed.candidates]
    else:
        spans: List[Tuple[int, int]] = []
        for _ in range(m):
            nxt = table.best_passage(spans)
            if nxt is None:
                break
            spans.append(nxt)
        spans.sort()
        while spans:                                        # drop candidates that the series hardly shows
            lw = table.set_weights(spans, m).detach()
            marg = [float(torch.logsumexp(torch.stack([lw[s] for s in range(1 << len(spans)) if s >> j & 1]), 0))
                    for j in range(len(spans))]
            low = int(np.argmin(marg))
            if cfg.min_candidate_weight <= 0 or marg[low] >= np.log(cfg.min_candidate_weight):
                break
            spans.pop(low)
    if not spans:
        return VehicleCandidates([], xi.new_zeros(1))
    log_w = table.set_weights(spans, m)
    log_p = table.passage_probability(m)
    assign = table.assignment(spans)
    times_in = torch.as_tensor(series.t0 + table.entries, dtype=xi.dtype, device=xi.device)
    times_out = torch.as_tensor(series.t0 + table.exits, dtype=xi.dtype, device=xi.device)
    rec_in = torch.as_tensor(table.entries > 0, device=xi.device)
    rec_out = torch.as_tensor(table.exits < table.n_seconds, device=xi.device)
    out = []
    for j, (a, b) in enumerate(spans):
        mine = torch.as_tensor(np.where(assign == j, 0.0, -BIG), dtype=xi.dtype, device=xi.device)
        chi_in = torch.exp(torch.logsumexp(log_p + mine, dim=1)) * rec_in        # by entry second
        chi_out = torch.exp(torch.logsumexp(log_p + mine, dim=0)) * rec_out      # by exit second
        old = fixed.candidates[j] if fixed is not None else None
        cand = Candidate(a, b, a > 0, b < table.n_seconds)
        if cand.has_in:
            i = int(np.searchsorted(table.entries, old.k_in)) if old is not None else int(torch.argmax(chi_in))
            cand.k_in = int(table.entries[i])
            cand.gap_in = series.gap_before(cand.k_in)
            cand.spread_in = (chi_in * (times_in - times_in[i]).abs()).sum() / chi_in.sum().clamp_min(1e-300)
            crossing_point(series, cand, cfg, median_shift)
        if cand.has_out:
            i = int(np.searchsorted(table.exits, old.k_out)) if old is not None else int(torch.argmax(chi_out))
            cand.k_out = int(table.exits[i])
            cand.gap_out = series.gap_before(cand.k_out)
            cand.spread_out = (chi_out * (times_out - times_out[i]).abs()).sum() / chi_out.sum().clamp_min(1e-300)
            cand.tau_out = series.t0 + cand.k_out
            cand.x_out = float(series.x[cand.k_out])
            cand.v_out = series.mean_speed(cand.k_out - int(cfg.speed_avg) + 1, cand.k_out)
        out.append(cand)
    return VehicleCandidates(out, log_w)


def assigned_count(labeled: Sequence[Tuple[int, int]], candidates: Sequence[Tuple[int, int]]) -> int:
    """Number of candidates to which the labeled passages of a series are assigned."""
    hit = set()
    for a, b in labeled:
        best, most = -1, 0
        for j, (ca, cb) in enumerate(candidates):
            shared = max(0, min(b, cb) - max(a, ca))
            if shared > most:
                best, most = j, shared
        if best >= 0:
            hit.add(best)
    return len(hit)
