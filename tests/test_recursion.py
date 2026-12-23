"""Evidence of the transitions and the recursion of Eqs. (16)-(18) against a scalar reference."""
import numpy as np
import pytest
import torch

from dataclasses import replace

from chronoloc.config import Road
from chronoloc.decoder import Observations, Record, ShockwaveDecoder
from chronoloc.passages import VehicleCandidates

from helpers import natural_parameters, random_vehicles, tiny_config, tiny_estimates
from reference import Reference


def setup_all(seed, n_vehicles=7, n_steps=6):
    rng = np.random.default_rng(seed)
    cfg = tiny_config(n_steps=n_steps)
    road = Road(u=12.0, w=5.0, kj=0.2, flow=0.25 + 0.1 * (seed % 3))
    record = Record("c", 1000.0 + 3.0 * seed, 500.0)
    est = tiny_estimates(cfg, seed)
    vehicles, obs = random_vehicles(cfg, record, road, n_vehicles, rng)
    decoder = ShockwaveDecoder(cfg)
    with torch.no_grad():
        decoder.raw_scale.fill_(float(np.log(np.expm1(1.0))))       # lambda_sigma = 1: scales equal the spreads
        decoder.raw_ar_sd.fill_(float(np.log(np.expm1(0.5))))       # a well-conditioned chain of arrival states
        prob = decoder.prepare(record, road, obs, est)
        site, t_rel = decoder.release_times(prob)
        extra = np.array([prob.grid.t_start + 17.0, prob.grid.t_start + 33.5])   # release times inside a step
        site = np.concatenate([site, np.zeros(2, dtype=int), np.ones(2, dtype=int)])
        t_rel = np.concatenate([t_rel, extra, extra])
    ref = Reference(cfg, road, record, vehicles, est, natural_parameters(decoder))
    return decoder, prob, site, t_rel, ref, obs


def setup(seed, n_vehicles=7, n_steps=6):
    return setup_all(seed, n_vehicles, n_steps)[:5]


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_transition_evidence_equals_reference(seed):
    decoder, prob, site, t_rel, ref = setup(seed, n_vehicles=9, n_steps=8)
    g = prob.grid
    checked = 0
    with torch.no_grad():
        for n in range(g.n_steps):
            lam = decoder.transition_evidence(prob, site, t_rel, n).numpy()
            for p in range(site.size):
                x0, tc = float(g.x_cells[site[p]]), float(t_rel[p])
                for ell in range(g.n_len):
                    if ref.ended(n, ell, tc):
                        continue
                    for ki, k in enumerate(g.ks):
                        if not 0 <= ell + k < g.n_len:
                            continue
                        want = ref.evidence(n, ell, ell + k, x0, tc)
                        got = np.exp(lam[p, ell, ki]) if lam[p, ell, ki] > -1e29 else 0.0
                        assert got == pytest.approx(want, rel=1e-9, abs=1e-300), (n, p, ell, k)
                        checked += 1
    assert checked > 1000


@pytest.mark.parametrize("seed", [0, 1])
def test_recursion_equals_enumeration(seed):
    decoder, prob, site, t_rel, ref = setup(seed)
    with torch.no_grad():
        log_gamma = decoder.recursion(prob, site, t_rel).numpy()
    checked = 0
    for p in range(site.size):
        for n in range(prob.grid.n_onset):
            if prob.grid.time(n) >= t_rel[p]:
                assert log_gamma[p, n] < -1e29
                continue
            want = ref.gamma_enum(n, float(prob.grid.x_cells[site[p]]), float(t_rel[p]))
            got = np.exp(log_gamma[p, n]) if log_gamma[p, n] > -1e29 else 0.0
            assert got == pytest.approx(want, rel=1e-8, abs=1e-300), (p, n, got, want)
            checked += 1
    assert checked > 20


def test_empty_queue_transition_carries_no_evidence():
    decoder, prob, site, t_rel, ref = setup(5, n_vehicles=12, n_steps=8)
    g = prob.grid
    k_zero = int(-g.k_min)
    passes = 0
    with torch.no_grad():
        for n in range(g.n_steps):
            lam = decoder.transition_evidence(prob, site, t_rel, n)
            assert torch.all(lam[:, 0, k_zero] == 0.0)
            for p in range(site.size):
                x0 = float(g.x_cells[site[p]])
                met, inside, ok = ref.sets(n, 0, 0, x0, float(t_rel[p]))
                assert met == [] and inside == [] and ok
                # vehicles do pass the site in this step, so the rule is not vacuous
                t_a, t_b = g.time(n), g.time(n + 1)
                for v in ref.veh:
                    lo, hi = max(t_a, v["t"][0]), min(t_b, v["t"][-1])
                    passes += int(hi > lo and ref.path(v, lo) < x0 <= ref.path(v, hi))
    assert passes > 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_each_vehicle_is_counted_once(seed):
    """Lemma 1 on the transitions that the layer forms: along admissible transitions a vehicle counts at most once.

    A vehicle without candidates contributes log(gamma) to the evidence of a transition whenever it is in C_n or
    J_n. With one such vehicle at a time, the evidence summed along a sequence of admissible transitions is
    therefore log(gamma) times the number of times the vehicle is counted.
    """
    rng = np.random.default_rng(100 + seed)
    cfg = tiny_config(n_steps=10)
    road = Road(u=12.0, w=5.0, kj=0.2, flow=0.3)
    record = Record("c", 1000.0 + 3.0 * seed, 500.0)
    est = tiny_estimates(cfg, seed)
    _, obs = random_vehicles(cfg, record, road, 12, rng)
    decoder = ShockwaveDecoder(cfg)
    log_gamma = float(np.log(decoder.describe()["gamma"]))
    walks = counted = 0
    for s in obs.series:
        one = Observations([s], [VehicleCandidates([], torch.zeros(1, dtype=torch.float64))])
        with torch.no_grad():
            prob = decoder.prepare(record, road, one, est)
            site, t_rel = decoder.release_times(prob)
            g = prob.grid
            extra = np.array([g.t_start + 17.0, g.t_start + 33.5, g.t_start + 58.0])
            site = np.concatenate([site, np.zeros(3, dtype=int), np.full(3, g.n_x - 1)])
            t_rel = np.concatenate([t_rel, extra, extra])
            lam = torch.stack([decoder.transition_evidence(prob, site, t_rel, n) for n in range(g.n_steps)]).numpy()
        for _ in range(150):
            p = int(rng.integers(site.size))
            tc = float(t_rel[p])
            n = int(rng.integers(0, max(int((tc - g.t_start) // g.step), 1)))
            ell, total, ok = 0, 0.0, True
            while n < g.n_steps:
                f0 = road.w * (g.time(n) - tc)
                if f0 >= -1e-9 and ell * g.dl <= f0 + 1e-9:          # the queue has ended
                    break
                moves = [(ki, ell + int(k)) for ki, k in enumerate(g.ks)
                         if 0 <= ell + k < g.n_len and lam[n, p, ell, ki] > -1e29]
                if not moves:
                    ok = False
                    break
                ki, ell2 = moves[int(rng.integers(len(moves)))]
                total += lam[n, p, ell, ki]
                ell, n = ell2, n + 1
            if ok:
                walks += 1
                times = total / log_gamma
                assert min(abs(times), abs(times - 1.0)) < 1e-9, (s.vehicle, p, times)
                counted += int(round(times))
    assert walks > 500 and counted > 50


@pytest.mark.parametrize("seed", [0, 1])
def test_recursion_with_maxima_equals_enumeration(seed):
    """The recursion with maxima gives the value of the single most probable sequence of states."""
    decoder, prob, site, t_rel, ref = setup(seed)
    with torch.no_grad():
        log_best = decoder.recursion(prob, site, t_rel, mode="max").numpy()
    g = prob.grid
    checked = 0
    for p in range(site.size):
        x0, tc = float(g.x_cells[site[p]]), float(t_rel[p])
        for n in range(g.n_onset):
            if g.time(n) >= tc:
                continue
            want = ref.best_enum(n, x0, tc)[0]
            got = np.exp(log_best[p, n]) if log_best[p, n] > -1e29 else 0.0
            assert got == pytest.approx(want, rel=1e-8, abs=1e-300), (p, n)
            checked += int(want > 0)
    assert checked > 20


def test_most_probable_queue_is_the_best_sequence_of_its_onset_and_release():
    """The lengths read back from the choices of the recursion attain the maximum of the enumeration."""
    found = 0
    for seed in range(6):
        decoder, prob, site, t_rel, ref, obs = setup_all(seed)
        est = replace(prob.est, p_no_queue=1e-12)                 # so that the best queue is kept
        queue = decoder.most_probable_queue(prob.record, prob.road, obs, est)
        if queue is None:
            continue
        found += 1
        g = prob.grid
        n_on = int(round((queue.t_onset - g.t_start) / g.step))
        lengths = tuple(int(round(v / g.dl)) for v in queue.lengths)
        best = ref.best_enum(n_on, queue.x0, queue.t_release)[0]
        along = ref.best_enum(n_on, queue.x0, queue.t_release, lengths)[0]
        assert best > 0 and along == pytest.approx(best, rel=1e-8)
        assert lengths[0] == 0 and queue.t_onset < queue.t_release
    assert found >= 2


def test_no_queue_rule_by_posterior_probability():
    """With the rule "posterior", no queue is kept exactly when the posterior probability of no queue exceeds 0.5."""
    kept = dropped = 0
    for seed in range(8):
        decoder, prob, site, t_rel, ref, obs = setup_all(seed)
        decoder.cfg = replace(decoder.cfg, decoder=replace(decoder.cfg.decoder, no_queue_rule="posterior"))
        for p_none in (0.05, 0.6, 0.97):
            est = replace(prob.est, p_no_queue=p_none)
            with torch.no_grad():
                decoded = decoder.decode(prob.record, prob.road, obs, est)
            queue = decoder.most_probable_queue(prob.record, prob.road, obs, est)
            if decoded.p_no_queue > 0.5:
                assert queue is None
                dropped += 1
            elif queue is not None:                               # otherwise the best sequence has no length
                assert max(queue.lengths) > 0
                kept += 1
    assert kept > 0 and dropped > 0


def test_no_queue_rule_by_the_most_probable_sequence():
    """With the rule "max", a queue is kept exactly when its best sequence outweighs the state without a queue."""
    kept = 0
    for seed in range(6):
        decoder, prob, _, _, ref, obs = setup_all(seed)
        decoder.cfg = replace(decoder.cfg, decoder=replace(decoder.cfg.decoder, no_queue_rule="max"))
        g, est = prob.grid, prob.est
        site, t_rel = decoder.release_times(prob)
        p_t = est.time_prior(prob.record.t_rep, g.time(np.arange(g.n_occ + 1)))
        p_x = est.position_prior(prob.record.x_rep, g.x_edges)
        p_lag = est.lag_pmf(g.step, decoder.cfg.decoder.lag_max)
        onset = g.time(np.arange(g.n_onset))
        p_onset = [sum(p_t[n - k] * p_lag[k] for k in range(p_lag.size) if 0 <= n - k < g.n_occ)
                   for n in range(g.n_onset)]
        best, longest = 0.0, 0
        for c in range(g.n_x):
            rows = np.flatnonzero(site == c)
            mass = est.release_mass(onset, t_rel[rows])                  # by onset and release time
            for j, p in enumerate(rows):
                for n in range(g.n_onset):
                    if onset[n] < t_rel[p] and mass[n, j] > 0:
                        value, lengths = ref.best_enum(n, float(g.x_cells[c]), float(t_rel[p]))
                        value *= p_x[c] * p_onset[n] * mass[n, j]
                        if value > best:
                            best, longest = value, max(lengths)
        threshold = best / (1.0 + best)                                  # (1 - pi_0) * best = pi_0
        below = decoder.most_probable_queue(prob.record, prob.road, obs, replace(est, p_no_queue=0.8 * threshold))
        above = decoder.most_probable_queue(prob.record, prob.road, obs, replace(est, p_no_queue=1.25 * threshold))
        assert above is None
        assert (below is not None) == (longest > 0)                      # a queue without length is no queue
        kept += int(below is not None)
    assert kept >= 1
