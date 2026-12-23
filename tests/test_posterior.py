"""Normalization of the posterior and of the pieces it is built from."""
import numpy as np
import pytest
import torch

from chronoloc.config import Road
from chronoloc.decoder import Observations, Record, ShockwaveDecoder
from chronoloc.evidence import pick_scale
from chronoloc.priors import Estimates
from chronoloc.queue_model import ar1_matrix, flow_states, length_transition, redraw_matrix, stationary

from helpers import random_vehicles, tiny_config, tiny_estimates


def problem(seed=0, n=6):
    cfg = tiny_config(n_steps=8)
    road = Road(u=12.0, w=5.0, kj=0.2, flow=0.3)
    record = Record("c", 1000.0, 500.0)
    est = tiny_estimates(cfg, seed)
    _, obs = random_vehicles(cfg, record, road, n, np.random.default_rng(seed))
    return cfg, road, record, est, obs


def test_posterior_sums_to_one_and_no_queue_probability():
    cfg, road, record, est, obs = problem()
    dec = ShockwaveDecoder(cfg)
    with torch.no_grad():
        out = dec.decode(record, road, obs, est)
    post = out.posterior
    assert post.shape == (out.grid.n_t, out.grid.n_x)
    assert post.sum() == pytest.approx(1.0, abs=1e-10)
    assert out.prior.sum() == pytest.approx(1.0, abs=1e-10)
    assert 0.0 <= out.p_no_queue <= 1.0
    # the posterior probability of a crash without a queue is pi_0 divided by the prior mean of Lambda
    lam = torch.exp(out.log_evidence).numpy()                     # (onset, x)
    g = out.grid
    lag = est.lag_pmf(g.step, cfg.decoder.lag_max)
    p_t = est.time_prior(record.t_rep, g.time(np.arange(g.n_occ + 1)))
    p_x = est.position_prior(record.x_rep, g.x_edges)
    mean = sum(p_t[n] * p_x[c] * lag[k] * lam[n + k, c]
               for n in range(g.n_occ) for c in range(g.n_x) for k in range(lag.size))
    assert out.p_no_queue == pytest.approx(est.p_no_queue / mean, rel=1e-9)


def test_without_probe_data_the_posterior_equals_the_prior():
    cfg, road, record, est, _ = problem()
    dec = ShockwaveDecoder(cfg)
    with torch.no_grad():
        out = dec.decode(record, road, Observations([], []), est)
    assert np.allclose(out.posterior, out.prior, atol=1e-12)
    assert out.p_no_queue == pytest.approx(est.p_no_queue, rel=1e-9)


def test_release_probabilities_sum_to_one():
    cfg, road, record, est, obs = problem(1)
    dec = ShockwaveDecoder(cfg)
    with torch.no_grad():
        prob = dec.prepare(record, road, obs, est)
        site, t_rel = dec.release_times(prob)
    onset = prob.grid.time(np.arange(prob.grid.n_onset))
    for c in range(prob.grid.n_x):
        tc = t_rel[site == c]
        assert np.all(np.diff(tc) > 0)
        mass = est.release_mass(onset, tc)
        rows = onset < tc.max()
        assert np.allclose(mass[rows].sum(axis=1), 1.0, atol=1e-12)
        assert np.all(mass[onset[:, None] >= tc[None, :]] == 0.0)


def test_length_transition_keeps_the_mean_and_flow_matrices_are_stochastic():
    road = Road(u=27.0, w=5.0, kj=0.2, flow=0.45)
    _, _, s = flow_states(road, 0.45, (-0.75, -0.25, 0.0, 0.5), (0.0, 0.2, 0.6, 0.8))
    assert np.all(s > -road.u) and np.all(s < road.w)             # Eq. (9) for flows below capacity
    n_len, dl, step = 40, 25.0, 10.0
    lower, p_up = length_transition(n_len, dl, step, s)
    lengths = np.arange(n_len)[:, None, None] * dl
    mean = (1 - p_up) * lower * dl + p_up * np.minimum(lower + 1, n_len - 1) * dl
    assert np.allclose(mean, np.clip(lengths + s[None] * step, 0.0, (n_len - 1) * dl), atol=1e-9)
    levels = torch.tensor([-0.5, 0.0, 0.5], dtype=torch.float64)
    p_a = ar1_matrix(levels, torch.tensor(0.9, dtype=torch.float64), torch.tensor(0.3, dtype=torch.float64))
    p_d = redraw_matrix(torch.tensor(0.1, dtype=torch.float64), torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64))
    for m in (p_a, p_d):
        assert torch.allclose(m.sum(dim=1), torch.ones(3, dtype=torch.float64))
        pi = stationary(m)
        assert torch.allclose(pi @ m, pi, atol=1e-12) and float(pi.sum()) == pytest.approx(1.0)


def test_gantry_arrival_changes_the_evidence_only_where_the_back_passes_the_gantry():
    from chronoloc.decoder import GantryArrival

    cfg, road, record, est, obs = problem(2)
    dec = ShockwaveDecoder(cfg)
    with torch.no_grad():
        plain = dec.prepare(record, road, obs, est)
        site, t_rel = dec.release_times(plain)
        g = plain.grid
        gantry = GantryArrival(x=float(g.x_cells[0] - 60.0), t=float(g.time(3)), scale=20.0)
        with_g = dec.prepare(record, road, obs, est, gantry=gantry)
        diff = 0
        for n in range(g.n_steps):
            a = dec.transition_evidence(plain, site, t_rel, n)
            b = dec.transition_evidence(with_g, site, t_rel, n)
            for p in range(site.size):
                x0 = float(g.x_cells[site[p]])
                for ell in range(g.n_len):
                    for ki, k in enumerate(g.ks):
                        passes = k > 0 and x0 - ell * g.dl > gantry.x >= x0 - (ell + k) * g.dl
                        same = bool(torch.isclose(a[p, ell, ki], b[p, ell, ki], atol=1e-12))
                        if not passes:
                            assert same
                        diff += int(not same)
    assert diff > 0


def test_gantry_scales_by_flow_class():
    from chronoloc.priors import gantry_scale_for, gantry_scales

    flows = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    errors = np.array([100.0, -140.0, 60.0, -40.0, 20.0, -10.0])
    cuts, scales = gantry_scales(errors, flows)
    assert scales == pytest.approx([120.0, 50.0, 15.0])           # the arrival shows more sharply in dense traffic
    assert gantry_scale_for(0.05, cuts, scales) == pytest.approx(120.0)
    assert gantry_scale_for(0.55, cuts, scales) == pytest.approx(15.0)


def test_occurrence_cell_of_an_onset_follows_the_lag():
    """Evidence for one onset step only: the posterior lies in the cells that the lag distribution reaches from it."""
    cfg = tiny_config(n_steps=10)
    road = Road(u=12.0, w=5.0, kj=0.2, flow=0.3)
    record = Record("c", 1000.0, 500.0)
    rng = np.random.default_rng(0)
    est = Estimates.fit(cfg, rng.uniform(-10, 20, 400), rng.normal(0, 30, 40), np.full(60, 7.0),
                        rng.uniform(5, 35, 30), np.ones(40, dtype=bool), [0, 1, 1])
    dec = ShockwaveDecoder(cfg)
    with torch.no_grad():
        prob = dec.prepare(record, road, Observations([], []), est)
        site, t_rel = dec.release_times(prob)
        g = prob.grid
        n_star = 2                                                   # a queue that starts at t_start + 20 s
        log_gamma = torch.full((site.size, g.n_onset), -1e30, dtype=torch.float64)
        log_gamma[:, n_star] = 0.0
        log_post = dec.assemble(prob, site, t_rel, log_gamma)[0]
    by_time = torch.exp(log_post).sum(dim=1).numpy()
    # lags near 7 s lie in (0, 10]: the crash is in the step before the onset, [t_start + 10, t_start + 20)
    assert g.t_edges[1] <= g.time(n_star) - 7.0 < g.t_edges[2]
    assert int(np.argmax(by_time)) == 1 and by_time[1] > 0.9
    pmf = est.lag_pmf(10.0, 10.0)
    assert pmf[0] == pytest.approx(0.0, abs=1e-12) and pmf.sum() == pytest.approx(1.0)


def test_stationary_distribution_at_a_small_spread_of_the_arrival_state():
    levels = torch.tensor([-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75], dtype=torch.float64)
    coef = torch.tensor(0.95, dtype=torch.float64)
    for sd in (0.3, 0.1, 0.05):
        p = ar1_matrix(levels, coef, torch.tensor(sd, dtype=torch.float64))
        pi = stationary(p)
        assert float(pi.min()) >= 0 and float(pi.sum()) == pytest.approx(1.0)
        assert torch.allclose(pi @ p, pi, atol=1e-10) and torch.allclose(pi, pi.flip(0), atol=1e-8)
    with pytest.raises(FloatingPointError):
        stationary(ar1_matrix(levels, coef, torch.tensor(0.02, dtype=torch.float64)))
    dec = ShockwaveDecoder()                                         # sigma_a cannot fall below its lower bound
    with torch.no_grad():
        dec.raw_ar_sd.fill_(-50.0)
    assert float(dec.ar_sd.detach()) == pytest.approx(0.2 * 0.25)
    stationary(ar1_matrix(levels, dec.ar_coef, dec.ar_sd))


def test_release_times_are_refined_around_the_exit_picks():
    cfg = tiny_config(n_steps=8)
    road = Road(u=12.0, w=5.0, kj=0.2, flow=0.3)
    record = Record("c", 1000.0, 500.0)
    est = tiny_estimates(cfg)
    _, obs = random_vehicles(cfg, record, road, 8, np.random.default_rng(5))
    dec = ShockwaveDecoder(cfg)
    with torch.no_grad():
        prob = dec.prepare(record, road, obs, est)
        site, t_rel = dec.release_times(prob)
    g, d = prob.grid, cfg.decoder
    found = 0
    for vc in obs.candidates:
        for c in vc.candidates:
            if not c.has_out:
                continue
            scale = float(pick_scale(c.spread_out, c.gap_out, dec.scale_factor.detach(), cfg.encoder.sigma_min))
            b0 = d.sigma_pos + c.v_out * scale
            for j, x0 in enumerate(g.x_cells):
                if c.x_out >= x0:
                    continue
                base = c.tau_out - (x0 - c.x_out) / road.w
                wanted = [base + sign * m * b0 / road.w for m in d.release_refinement for sign in (-1, 1)] + [base]
                have = t_rel[site == j]
                lo, hi = have.min(), have.max()
                for t in wanted:
                    if lo < t < hi:
                        assert np.min(np.abs(have - t)) < 2e-3, (j, t)
                        found += 1
    assert found > 20
