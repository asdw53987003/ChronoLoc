"""Small problems shared by the tests."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from chronoloc.config import Config, DecoderConfig, EncoderConfig, Road, WindowConfig
from chronoloc.decoder import Observations, Record
from chronoloc.passages import Candidate, VehicleCandidates
from chronoloc.priors import Estimates
from chronoloc.trajectory import Series


def tiny_config(n_steps: int = 6, arrival=(-0.3, 0.4), discharge=(0.2, 0.5)) -> Config:
    """Windows of a few steps and cells, small enough to enumerate every sequence of queue states."""
    return Config(
        window=WindowConfig(t_before=20.0, t_after=10.0, x_upstream=50.0, x_downstream=50.0,
                            t_extra=10.0 * n_steps - 30.0, x_extra=150.0, cell_t=10.0, cell_x=50.0),
        encoder=EncoderConfig(max_passages=2),
        decoder=replace(DecoderConfig(), step=10.0, length_step=50.0, arrival_levels=arrival,
                        discharge_levels=discharge, lag_max=10.0, duration_max=40.0, release_spacing=20.0),
    )


def tiny_estimates(cfg: Config, seed: int = 0) -> Estimates:
    rng = np.random.default_rng(seed)
    return Estimates.fit(cfg, rng.normal(0, 8, 40), rng.normal(0, 30, 40), rng.uniform(0, 10, 30),
                         rng.uniform(5, 35, 30), rng.random(40) > 0.3, rng.integers(0, 3, 200))


def random_vehicles(cfg: Config, record: Record, road: Road, n: int, rng: np.random.Generator):
    """Vehicles with monotone paths, uneven first and last times and arbitrary candidates.

    Returns the list of dicts used by the scalar reference and the matching ``Observations``.
    """
    w = cfg.window
    t_lo, t_hi = record.t_rep - w.t_before, record.t_rep + w.t_after + w.t_extra
    x_lo, x_hi = record.x_rep - w.x_upstream - w.x_extra, record.x_rep + w.x_downstream
    vehicles, series, cands = [], [], []
    for i in range(n):
        t_a = float(np.floor(rng.uniform(t_lo, t_hi - 12)))
        dur = int(rng.integers(8, max(int(t_hi - t_a), 9)))
        t = t_a + np.arange(dur + 1.0)
        speed = np.where(rng.random(dur) < 0.5, rng.uniform(0.2, 3.0, dur), rng.uniform(6.0, road.u, dur))
        speed = np.repeat(speed[::4], 4)[:dur]
        x = rng.uniform(x_lo, x_hi - 100) + np.concatenate(([0.0], np.cumsum(speed)))
        keep = rng.random(t.size) > 0.15
        keep[0] = keep[-1] = True
        s = Series.from_points(i, t[keep], x[keep], np.gradient(x)[keep])
        n_c = int(rng.integers(0, 3))
        cl, objs = [], []
        for j in range(n_c):
            has_in = bool(rng.random() < 0.7)
            has_out = bool(rng.random() < 0.7)
            c = dict(has_in=has_in, has_out=has_out,
                     tau_b=float(rng.uniform(t[0], t[-1])), x_b=float(rng.uniform(x[0], x[-1])),
                     v_in=float(rng.uniform(5, 25)), sig_in=float(rng.uniform(1, 4)),
                     tau_out=float(rng.uniform(t[0], t[-1])), x_out=float(rng.uniform(x[0], x[-1])),
                     v_out=float(rng.uniform(0.5, 5)), sig_out=float(rng.uniform(1, 4)))
            cl.append(c)
            obj = Candidate(1 if has_in else 0, 5 if has_out else s.n_seconds, has_in, has_out)
            if has_in:
                obj.tau_b, obj.x_b, obj.v_in = c["tau_b"], c["x_b"], c["v_in"]
                obj.spread_in = torch.tensor(c["sig_in"], dtype=torch.float64)
            if has_out:
                obj.tau_out, obj.x_out, obj.v_out = c["tau_out"], c["x_out"], c["v_out"]
                obj.spread_out = torch.tensor(c["sig_out"], dtype=torch.float64)
            objs.append(obj)
        pi = rng.dirichlet(np.ones(1 << n_c))
        vehicles.append(dict(t=s.times[s.has], x=s.x[s.has], cands=cl, pi=pi))
        series.append(s)
        cands.append(VehicleCandidates(objs, torch.log(torch.tensor(pi, dtype=torch.float64))))
    return vehicles, Observations(series, cands)


def natural_parameters(decoder) -> dict:
    d = decoder.describe()
    return dict(gamma=d["gamma"], eps0=d["epsilon_0"], c_a=d["c_a"], sigma_a=d["sigma_a"], p_d=d["p_d"],
                pi_d=[float(v) for v in decoder.level_probs.detach()])
