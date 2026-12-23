"""Toy cases of Proposition 1 with nearly error-free observations.

The decoding layer is probabilistic, so the tests compare the evidence Lambda of the values that the proposition
calls consistent with the observations against the evidence of the values that it excludes.
"""
from dataclasses import replace

import numpy as np
import torch

from chronoloc.config import Config, DecoderConfig, EncoderConfig, Road, WindowConfig
from chronoloc.decoder import Observations, Record, ShockwaveDecoder
from chronoloc.passages import Candidate, VehicleCandidates
from chronoloc.priors import Estimates
from chronoloc.trajectory import Series

ROAD = Road(u=25.0, w=5.0, kj=0.2, flow=0.35)
X0, T_ONSET = 2012.5, 1040.0
DT = torch.float64


def config():
    return Config(
        window=WindowConfig(t_before=120.0, t_after=60.0, x_upstream=100.0, x_downstream=100.0, t_extra=420.0,
                            x_extra=600.0, cell_t=10.0, cell_x=25.0),
        encoder=EncoderConfig(max_passages=2, sigma_min=0.1),        # picks with almost no error
        decoder=replace(DecoderConfig(), step=10.0, length_step=25.0, arrival_levels=(-0.6, -0.2, 0.2, 0.6),
                        discharge_levels=(0.1, 0.3, 0.5), lag_max=60.0, duration_max=480.0, release_spacing=30.0,
                        sigma_pos=2.0, init_ar_sd=0.4, init_redraw=0.1),
    )


def estimates(cfg):
    rng = np.random.default_rng(0)
    return Estimates.fit(cfg, rng.uniform(-60, 120, 200), rng.uniform(-100, 100, 200), rng.uniform(0, 60, 100),
                         rng.uniform(0, 480, 200), rng.random(100) > 0.3, [0, 1, 1, 0, 1, 2])


def vehicle(idx, t_from, t_to, entry=None, exit_=None, x_start=1400.0):
    """A path that travels freely, joins the queue at ``entry`` = (t, x) and leaves it at ``exit_`` = (t, x)."""
    t = np.arange(t_from, t_to + 1.0)
    if entry is None:
        x = x_start + ROAD.u * (t - t[0])
        return Series.from_points(idx, t, x, np.full(t.size, ROAD.u)), VehicleCandidates([], torch.zeros(1, dtype=DT))
    (t_b, x_b), (t_out, x_out) = entry, exit_
    x = np.where(t <= t_b, x_b - ROAD.u * (t_b - t),
                 np.where(t <= t_out, x_b + (x_out - x_b) * (t - t_b) / (t_out - t_b), x_out + ROAD.u * (t - t_out)))
    s = Series.from_points(idx, t, x, np.gradient(x))
    k_in, k_out = int(t_b - t[0]), int(t_out - t[0])
    c = Candidate(k_in, k_out, True, True, k_in, k_out, tau_in=t_b, x_in=x_b, tau_b=t_b, x_b=x_b, v_in=ROAD.u,
                  tau_out=t_out, x_out=x_out, v_out=(x_out - x_b) / (t_out - t_b),
                  spread_in=torch.tensor(0.1, dtype=DT), spread_out=torch.tensor(0.1, dtype=DT))
    return s, VehicleCandidates([c], torch.log(torch.tensor([0.02, 0.98], dtype=DT)))


def evidence(vehicles):
    """log Lambda by onset step and position, with the grid of the record."""
    cfg = config()
    record = Record("toy", T_ONSET + 20.0, 2000.0)
    dec = ShockwaveDecoder(cfg)
    obs = Observations([v[0] for v in vehicles], [v[1] for v in vehicles])
    with torch.no_grad():
        out = dec.decode(record, ROAD, obs, estimates(cfg))
    return out.log_evidence.numpy(), out.grid, out


def test_part_a_two_exits_at_one_place_identify_the_position():
    # two vehicles leave the queue at the same place at different times, while the crash still blocks the road
    v1 = vehicle(1, 1020.0, 1200.0, entry=(1060.0, 1980.0), exit_=(1100.0, X0))
    v2 = vehicle(2, 1040.0, 1300.0, entry=(1110.0, 1890.0), exit_=(1220.0, X0))
    log_lam, grid, out = evidence([v1, v2])
    best = log_lam.max(axis=0)                                  # by position
    site = int(np.argmin(np.abs(grid.x_cells - X0)))
    assert int(np.argmax(best)) == site
    others = np.delete(best, site)
    assert best[site] - others.max() > np.log(1e3)
    assert out.posterior.sum(axis=0)[site] > 0.99


def test_part_b_one_exit_bounds_the_position_from_upstream_only():
    v1 = vehicle(1, 1020.0, 1300.0, entry=(1080.0, 1940.0), exit_=(1180.0, X0))
    log_lam, grid, _ = evidence([v1])
    best = log_lam.max(axis=0)
    site = int(np.argmin(np.abs(grid.x_cells - X0)))
    downstream, upstream = best[site + 1:], best[:site]
    # positions upstream of the exit point are excluded; every position downstream of it stays consistent
    assert best[site] - upstream.max() > np.log(1e3)
    assert best[site] - downstream.min() < np.log(1e3)
    assert downstream.min() - upstream.max() > np.log(10.0)


def test_part_c_the_first_entry_and_the_last_undelayed_vehicle_bound_the_onset():
    # an undelayed vehicle passes x0 at t_u; the first vehicle that joins the queue crosses its back at (tau_b, x_b)
    t_u = 1000.0
    free = vehicle(0, t_u - (X0 - 1400.0) / ROAD.u, t_u + 4.0)
    tau_b, x_b = 1120.0, X0 - 150.0
    first = vehicle(1, 1040.0, 1400.0, entry=(tau_b, x_b), exit_=(1330.0, X0))
    log_lam, grid, _ = evidence([free, first])
    site = int(np.argmin(np.abs(grid.x_cells - X0)))
    onset = grid.time(np.arange(grid.n_onset))
    lam = log_lam[:, site]
    t_bar = tau_b - (X0 - x_b) / ROAD.w                          # 1090 s
    inside = (onset >= t_u) & (onset < t_bar - grid.step)
    late = onset >= t_bar + grid.step                            # the back cannot reach the crossing point in time
    early = onset <= t_u - 2 * grid.step                         # the undelayed vehicle would have met the queue
    assert inside.any() and late.any() and early.any()
    assert lam[inside].max() - lam[late].max() > np.log(1e2)
    assert lam[inside].max() - lam[early].max() > np.log(3.0)
    assert int(np.argmax(lam)) in np.flatnonzero((onset >= t_u - grid.step) & (onset < t_bar + grid.step))
