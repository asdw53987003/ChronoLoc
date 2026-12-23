"""Candidates, picks and crossing points of one vehicle (Sections 3.3.3, S1.2 and A.3) and labels (S1.2)."""
import itertools
from dataclasses import replace

import numpy as np
import pytest
import torch

from chronoloc.config import EncoderConfig
from chronoloc.evidence import pick_scale
from chronoloc.labels import label_series
from chronoloc.passages import Candidate, crossing_point, vehicle_candidates
from chronoloc.queue_model import QueuePath
from chronoloc.trajectory import Series


def enumerate_sequences(xi, eta_in, eta_out, m_max):
    """Every sequence of at most ``m_max`` passages with its probability, from Eqs. (6)-(7)."""
    k = len(xi)
    passages = [(a, b) for a in range(k) for b in range(a + 1, k + 1)]
    score = lambda a, b: xi[a:b].sum() + (eta_in[a] if a > 0 else 0.0) + (eta_out[b] if b < k else 0.0)
    seqs = [()]
    for m in range(1, m_max + 1):
        seqs += [c for c in itertools.combinations(passages, m) if all(c[i + 1][0] > c[i][1] for i in range(m - 1))]
    scores = np.array([sum(score(a, b) for a, b in s) for s in seqs])
    return seqs, np.exp(scores - np.logaddexp.reduce(scores))


def test_candidate_weights_picks_and_spreads_equal_enumeration():
    rng = np.random.default_rng(3)
    picks = 0
    for _ in range(40):
        m_max, k = int(rng.integers(1, 4)), int(rng.integers(4, 10))
        xi, eta_in, eta_out = rng.normal(0.3, 1.5, k), rng.normal(-0.5, 1, k), rng.normal(-0.5, 1, k)
        scored = rng.random(k) < 0.75
        eta_in[~scored] = eta_out[~scored] = -np.inf
        seqs, prob = enumerate_sequences(xi, eta_in, eta_out, m_max)
        cfg = replace(EncoderConfig(), max_passages=m_max, min_candidate_weight=0.0)
        series = Series.from_points("v", np.arange(k), 10.0 * np.arange(k), np.full(k, 10.0))
        vc = vehicle_candidates(series, torch.tensor(xi), torch.tensor(eta_in), torch.tensor(eta_out), cfg)
        spans = [(c.a, c.b) for c in vc.candidates]
        assert all(spans[j + 1][0] >= spans[j][1] for j in range(len(spans) - 1))       # disjoint, in the order of time
        single = {s[0]: p for s, p in zip(seqs, prob) if len(s) == 1}
        if single:
            assert max(single, key=single.get) in spans                                  # most probable single passage

        def assigned(passage):
            shared = [max(0, min(passage[1], b) - max(passage[0], a)) for a, b in spans]
            return int(np.argmax(shared)) if shared and max(shared) > 0 else -1

        weights = np.zeros(1 << len(spans))
        chi_in, chi_out = np.zeros((len(spans), k + 1)), np.zeros((len(spans), k + 1))
        for seq, pr in zip(seqs, prob):
            mask = 0
            for passage in seq:
                j = assigned(passage)
                if j >= 0:
                    mask |= 1 << j
                    chi_in[j, passage[0]] += pr * (passage[0] > 0)
                    chi_out[j, passage[1]] += pr * (passage[1] < k)
            weights[mask] += pr
        assert np.allclose(torch.exp(vc.log_weights).numpy(), weights, atol=1e-12)
        seconds = np.arange(k + 1)
        for j, c in enumerate(vc.candidates):
            for has, pick, spread, chi in ((c.has_in, c.k_in, c.spread_in, chi_in[j]),
                                           (c.has_out, c.k_out, c.spread_out, chi_out[j])):
                if has:
                    assert pick == int(np.argmax(chi))
                    assert float(spread) == pytest.approx((chi * np.abs(seconds - pick)).sum() / chi.sum(), abs=1e-10)
                    picks += 1
    assert picks > 40


def test_crossing_point_is_the_intersection_of_the_approach_and_the_queue_line():
    cfg = EncoderConfig()
    t = np.arange(0, 260.0)
    v = np.where(t < 100, 25.0, np.where(t < 112, 25.0 - (t - 100) * 23.0 / 12.0, 2.0))
    x = np.concatenate(([0.0], np.cumsum(v[:-1])))
    series = Series.from_points("a", t, x, v)
    cand = Candidate(100, 200, True, True, k_in=99, k_out=200)
    crossing_point(series, cand, cfg, median_shift=3.0)
    k_in = 99
    k_slow = k_in + 1 + int(np.flatnonzero(v[k_in + 1:] < cfg.v_slow)[0])
    v_in, v_q = v[k_in - 9:k_in + 1].mean(), v[k_slow:k_slow + 10].mean()
    tau = (x[k_slow] - x[k_in] - v_q * (t[k_slow] - t[k_in])) / (v_in - v_q)             # Eq. (A.2)
    assert cand.tau_b == pytest.approx(t[k_in] + tau) and cand.x_b == pytest.approx(x[k_in] + v_in * tau)
    assert cand.x_b == pytest.approx(x[k_slow] + v_q * (cand.tau_b - t[k_slow]))         # on the queue line as well
    assert t[k_in] < cand.tau_b < t[k_slow] and cand.v_in == pytest.approx(25.0)
    # no second below the slow speed within the search span: the median shift along the approach line
    v2 = np.where(t < 100, 25.0, 12.0)
    series2 = Series.from_points("b", t, np.concatenate(([0.0], np.cumsum(v2[:-1]))), v2)
    cand2 = Candidate(100, 200, True, True, k_in=99, k_out=200)
    crossing_point(series2, cand2, cfg, median_shift=3.0)
    assert cand2.tau_b - cand2.tau_in == pytest.approx(3.0) and cand2.x_b - cand2.x_in == pytest.approx(75.0)


def test_error_scale_of_a_pick():
    """max{sigma_min, half the gap before the pick, lambda_sigma times the spread} (Section A.3)."""
    factor = torch.tensor(1.5, dtype=torch.float64)
    spread = lambda z: torch.tensor(z, dtype=torch.float64)
    assert float(pick_scale(spread(0.2), 0.0, factor, 1.0)) == pytest.approx(1.0)
    assert float(pick_scale(spread(3.0), 0.0, factor, 1.0)) == pytest.approx(4.5)
    assert float(pick_scale(spread(3.0), 20.0, factor, 1.0)) == pytest.approx(10.0)
    gaps = Series.from_points("g", [0, 1, 2, 10, 11], [0, 10, 20, 100, 110], [10, 10, 10, 10, 10])
    assert [gaps.gap_before(k) for k in (1, 10, 11)] == [0.0, 7.0, 0.0]


def test_labels_of_a_passage_through_a_verified_queue():
    cfg = EncoderConfig()
    queue = QueuePath(x0=3000.0, t_onset=0.0, t_release=600.0, step=10.0, lengths=np.full(80, 600.0), w=5.0)
    t = np.arange(0.0, 300.0)
    # free flow, deceleration from second 100, 3 m/s from second 110, acceleration from second 200
    v = np.where(t < 100, 25.0, np.where(t < 110, 25.0 - 2.2 * (t - 100), np.where(t < 200, 3.0,
                 np.minimum(3.0 + 1.0 * (t - 200), 25.0))))
    x = 2400.0 - (v[:105].sum()) + np.concatenate(([0.0], np.cumsum(v[:-1])))           # inside the queue when slow
    series = Series.from_points("a", t, x, v)
    labeled, masked = label_series(series, [queue], cfg)
    assert len(labeled) == 1
    a, b = labeled[0]
    assert a == int(np.flatnonzero(v[:110] >= cfg.v_free)[-1])                           # last second at or above 60 km/h
    k_return = int(np.flatnonzero((t >= 110) & (v >= cfg.v_return))[0])
    assert b == int(np.flatnonzero(v[:k_return] < cfg.v_slow)[-1])                       # last second below 20 km/h
    assert not masked.any()
    # the same slowdown away from any verified queue is not labeled and is masked with one unit on either side
    far = Series.from_points("b", t, x + 20000.0, v)
    labeled, masked = label_series(far, [queue], cfg)
    assert labeled == [] and masked[110:200].all() and masked[110 - cfg.unit_len] and not masked[50]
