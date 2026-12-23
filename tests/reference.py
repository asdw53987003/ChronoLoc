"""Scalar reference for the decoding layer, written directly from the definitions of Section 3.4.

It enumerates every sequence of queue states explicitly and evaluates the sets C_n and J_n, the admissibility of a
transition and the evidence terms one vehicle at a time. It is slow and only meant for small examples in the tests.
"""
from __future__ import annotations

import itertools
import math

import numpy as np


class Reference:
    def __init__(self, cfg, road, record, vehicles, est, params):
        """``vehicles``: list of dicts with ``t``, ``x`` (data points), ``cands`` (list of dicts) and ``pi`` (weights
        of the candidate sets by bit mask). ``params``: gamma, eps0, c_a, sigma_a, p_d, pi_d, sigma_in/out per pick
        are given inside the candidates."""
        w, d = cfg.window, cfg.decoder
        self.cfg, self.road, self.rec, self.veh, self.est, self.par = cfg, road, record, vehicles, est, params
        self.step, self.dl = d.step, d.length_step
        self.t_start = record.t_rep - w.t_before
        self.n_steps = int(round(w.duration / d.step))
        self.n_len = int(math.ceil(w.length / d.length_step)) + 1
        self.x_len = w.length
        self.levels_a, self.levels_d = list(d.arrival_levels), list(d.discharge_levels)
        self.m = cfg.encoder.max_passages
        g, e0 = params["gamma"], params["eps0"]
        pw = [e0 ** r for r in range(self.m + 1)]
        self.e = [p / sum(pw) for p in pw]
        self.gamma = g
        # transition matrices of the flow states
        la = np.array(self.levels_a)
        logit = -0.5 * ((la[None, :] - params["c_a"] * la[:, None]) / params["sigma_a"]) ** 2
        self.pa = np.exp(logit) / np.exp(logit).sum(axis=1, keepdims=True)
        pi_d = np.array(params["pi_d"])
        self.pd = (1 - params["p_d"]) * np.eye(len(pi_d)) + params["p_d"] * pi_d[None, :]
        vals, vecs = np.linalg.eig(self.pa.T)
        stat = np.real(vecs[:, np.argmin(np.abs(vals - 1))])
        self.stat = (stat / stat.sum())[:, None] * pi_d[None, :]
        # weights of Eq. (12)
        share = est.candidate_shares
        for v in self.veh:
            n_c = len(v["cands"])
            omega = [v["pi"][s] / share[bin(s).count("1")] for s in range(1 << n_c)]
            v["l0"] = sum(omega[s] * self.e[bin(s).count("1")] for s in range(1 << n_c))
            v["wt"] = [sum(omega[s] * self.e[bin(s).count("1") - 1] for s in range(1 << n_c) if s >> j & 1)
                       for j in range(n_c)]

    # ------------------------------------------------------------------ model pieces
    def time(self, n):
        return self.t_start + n * self.step

    def speed(self, n, a, d):
        r = self.road
        qa = min(float(r.historical_flow(self.time(n))) * math.exp(self.levels_a[a]), r.capacity)
        qd = self.levels_d[d] * r.capacity
        return (qa - qd) / (r.kj - qd / r.w - qa / r.u)

    def next_lengths(self, n, ell, a, d):
        target = min(max(ell * self.dl + self.speed(n, a, d) * self.step, 0.0), (self.n_len - 1) * self.dl) / self.dl
        lo = min(int(math.floor(target + 1e-12)), self.n_len - 1)
        p = target - lo
        if lo == self.n_len - 1 or p < 1e-12:
            return [(lo, 1.0)]
        return [(lo, 1.0 - p), (lo + 1, p)]

    def ended(self, n, ell, tc):
        f0 = self.road.w * (self.time(n) - tc)
        return f0 >= -1e-9 and ell * self.dl <= f0 + 1e-9

    @staticmethod
    def path(v, t):
        return float(np.interp(t, v["t"], v["x"]))

    def phi_out(self, v, c, x0, tc):
        d, w = self.cfg.decoder, self.road.w
        if not c["has_out"]:
            front = x0 - w * max(v["t"][-1] - tc, 0.0)
            return 1.0 if v["x"][-1] <= front else 0.0
        front = x0 - w * max(c["tau_out"] - tc, 0.0)
        norm = d.sigma_pos + c["v_out"] * c["sig_out"]
        scale = norm + w * min(c["sig_out"], max(c["tau_out"] - tc, 0.0))
        return math.exp(-abs(c["x_out"] - front) / scale) / (2 * norm)

    def sets(self, n, ell, ell2, x0, tc):
        """C_n(L -> L'), J_n(L -> L') as lists of vehicle indices, and whether the transition is admissible."""
        if ell == 0 and ell2 == 0:
            return [], [], True
        w, step = self.road.w, self.step
        t_n = self.time(n)
        s_back = (ell2 - ell) * self.dl / step
        back = lambda t: x0 - ell * self.dl - s_back * (t - t_n)
        front = lambda t: x0 - w * max(t - tc, 0.0)
        # time at which the queue ends within the step (the back meets the front after the release)
        t_end = math.inf
        if w - s_back > 1e-12:
            cand = (ell * self.dl - s_back * t_n + w * tc) / (w - s_back)
            if cand <= t_n + step + 1e-9 and cand >= tc - 1e-9:
                t_end = max(cand, t_n)
        met, inside, admissible = [], [], True
        for i, v in enumerate(self.veh):
            t_first, t_last = v["t"][0], v["t"][-1]
            if t_n <= t_first < t_n + step and t_first < t_end:
                if back(t_first) <= v["x"][0] <= front(t_first):
                    inside.append(i)
            t_s, t_e = max(t_n, t_first), min(t_n + step, t_last)
            if t_e > t_s:
                p_s, p_e = self.path(v, t_s), self.path(v, t_e)
                t_stop = min(t_e, t_end)
                p_stop = p_s + (p_e - p_s) * (t_stop - t_s) / (t_e - t_s)
                if p_s < back(t_s) and t_s < t_stop and p_stop >= back(t_stop):
                    met.append(i)
                elif (back(t_s) <= p_s <= front(t_s) and t_s < t_end and p_stop < back(t_stop)
                      and p_stop < front(t_stop) + (1e-9 if t_stop == t_end else 0.0)):
                    admissible = False
        return met, inside, admissible

    def evidence(self, n, ell, ell2, x0, tc):
        """lambda_n(L -> L') of Eq. (16)."""
        met, inside, admissible = self.sets(n, ell, ell2, x0, tc)
        if not admissible:
            return 0.0
        d = self.cfg.decoder
        t_n = self.time(n)
        s_back = (ell2 - ell) * self.dl / self.step
        back = lambda t: x0 - ell * self.dl - s_back * (t - t_n)
        out = 1.0
        for i in met:                                   # Eq. (13)
            v = self.veh[i]
            fit = 0.0
            for j, c in enumerate(v["cands"]):
                if not c["has_in"]:
                    continue
                scale = d.sigma_pos + max(c["v_in"] + s_back, 0.0) * c["sig_in"]
                norm = d.sigma_pos + c["v_in"] * c["sig_in"]
                phi_in = math.exp(-abs(c["x_b"] - back(c["tau_b"])) / scale) / (2 * norm)
                fit += v["wt"][j] * self.x_len ** (c["has_in"] + c["has_out"]) * phi_in * self.phi_out(v, c, x0, tc)
            out *= (self.gamma * v["l0"] + (1 - self.gamma) * fit) / v["l0"]
        for i in inside:                                # Eq. (14)
            v = self.veh[i]
            fit = sum(v["wt"][j] * self.x_len ** (c["has_in"] + c["has_out"]) * self.phi_out(v, c, x0, tc)
                      for j, c in enumerate(v["cands"]) if not c["has_in"])
            out *= (self.gamma * v["l0"] + (1 - self.gamma) * fit) / v["l0"]
        return out

    # ------------------------------------------------------------------ enumeration of all sequences of states
    def gamma_enum(self, n_on, x0, tc):
        """Gamma(t_n, x0, t_c) of Eq. (18) by enumerating every sequence of transitions from the onset."""
        n_a, n_d = len(self.levels_a), len(self.levels_d)
        grow = np.array([[self.speed(n_on, a, d) > 0 for d in range(n_d)] for a in range(n_a)])
        if not grow.any():
            return 0.0
        start = np.where(grow, self.stat, 0.0)
        start = start / start.sum()
        cache = {}

        def ev(n, ell, ell2):
            key = (n, ell, ell2)
            if key not in cache:
                cache[key] = self.evidence(n, ell, ell2, x0, tc)
            return cache[key]

        def walk(n, ell, a, d):
            if n == self.n_steps or self.ended(n, ell, tc):
                return 1.0
            total = 0.0
            for ell2, p_len in self.next_lengths(n, ell, a, d):
                lam = ev(n, ell, ell2)
                if lam == 0.0:
                    continue
                for a2, d2 in itertools.product(range(n_a), range(n_d)):
                    total += p_len * lam * self.pa[a, a2] * self.pd[d, d2] * walk(n + 1, ell2, a2, d2)
            return total

        return sum(start[a, d] * walk(n_on, 0, a, d) for a in range(n_a) for d in range(n_d) if start[a, d] > 0)

    def best_enum(self, n_on, x0, tc, lengths=None):
        """Largest product of Eq. (18) over single sequences of states from the onset, and the lengths that attain it.

        With ``lengths`` the sequence of lengths (in units of the length step) is prescribed and only the flow
        states are free.
        """
        n_a, n_d = len(self.levels_a), len(self.levels_d)
        grow = np.array([[self.speed(n_on, a, d) > 0 for d in range(n_d)] for a in range(n_a)])
        if not grow.any():
            return 0.0, ()
        start = np.where(grow, self.stat, 0.0)
        start = start / start.sum()
        memo = {}

        def walk(n, ell, a, d):
            key = (n, ell, a, d)
            if key in memo:
                return memo[key]
            if n == self.n_steps or self.ended(n, ell, tc):
                memo[key] = (1.0, (ell,))
                return memo[key]
            best = (0.0, (ell,))
            for ell2, p_len in self.next_lengths(n, ell, a, d):
                if lengths is not None and (n - n_on + 1 >= len(lengths) or lengths[n - n_on + 1] != ell2):
                    continue
                lam = self.evidence(n, ell, ell2, x0, tc)
                if lam == 0.0 or p_len == 0.0:
                    continue
                for a2, d2 in itertools.product(range(n_a), range(n_d)):
                    val, seq = walk(n + 1, ell2, a2, d2)
                    val = val * p_len * lam * self.pa[a, a2] * self.pd[d, d2]
                    if val > best[0]:
                        best = (val, (ell,) + seq)
            memo[key] = best
            return best

        out = (0.0, ())
        for a in range(n_a):
            for d in range(n_d):
                if start[a, d] > 0:
                    val, seq = walk(n_on, 0, a, d)
                    if start[a, d] * val > out[0]:
                        out = (start[a, d] * val, seq)
        return out
