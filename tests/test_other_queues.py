"""Evidence of the decoding layer with the queues of other records held fixed, against Eq. (S.1) written out.

The likelihood of a series is summed over every set of candidates and every order-preserving matching with the
queues on its path. The evidence of a vehicle in a transition of the decoded queue must equal the ratio of this
likelihood with and without the decoded queue, inserted at its place among the other queues.
"""
import math

import numpy as np
import pytest
import torch

from chronoloc.config import Road
from chronoloc.decoder import Record, ShockwaveDecoder
from chronoloc.evidence import other_cause, series_likelihood
from chronoloc.queue_model import QueuePath, relate_path

from helpers import natural_parameters, random_vehicles, tiny_config, tiny_estimates
from reference import Reference


def matchings(cands, queues):
    """All order-preserving matchings of the ordered lists ``cands`` and ``queues``, as lists of pairs."""
    if not cands:
        yield []
        return
    first, rest = cands[0], cands[1:]
    yield from matchings(rest, queues)
    for i, q in enumerate(queues):
        for more in matchings(rest, queues[i + 1:]):
            yield [(first, q)] + more


def likelihood(omega, e, gamma, f, n_c, n_q):
    """Eq. (S.1)."""
    total = 0.0
    for mask in range(1 << n_c):
        members = [j for j in range(n_c) if mask >> j & 1]
        for mu in matchings(members, list(range(n_q))):
            total += (omega[mask] * gamma ** (n_q - len(mu)) * (1 - gamma) ** len(mu) * e[len(members) - len(mu)]
                      * math.prod(f[j][q] for j, q in mu))
    return total


def test_series_likelihood_equals_the_sum_over_matchings():
    rng = np.random.default_rng(0)
    dt = torch.float64
    for n_c in (1, 2, 3):
        for n_q in (0, 1, 2, 3):
            for _ in range(5):
                omega, gamma = rng.random(1 << n_c), 0.2
                e = other_cause(torch.tensor(0.1, dtype=dt), max(n_c, 2)).numpy()
                f = rng.random((n_c, n_q)) * (rng.random((n_c, n_q)) > 0.3)
                got = series_likelihood(torch.tensor(omega), torch.tensor(e), torch.tensor(gamma, dtype=dt),
                                        [[torch.tensor(f[j][q]) for q in range(n_q)] for j in range(n_c)], n_c, n_q)
                assert float(got) == pytest.approx(likelihood(omega, e, gamma, f, n_c, n_q), rel=1e-12)


def match_term(v, c, rel, q, x_len, sigma_pos):
    """Match term of a candidate with a fixed queue: Eq. (13) through the back, Eq. (14) from inside, else zero."""
    kind, m, _ = rel
    if (kind == "back") != c["has_in"]:
        return 0.0
    term = 1.0
    if kind == "back":
        s_back = (q.lengths[m + 1] - q.lengths[m]) / q.step
        back = q.x0 - q.lengths[m] - s_back * (c["tau_b"] - (q.t_onset + m * q.step))
        norm = sigma_pos + c["v_in"] * c["sig_in"]
        term *= math.exp(-abs(c["x_b"] - back) / (sigma_pos + max(c["v_in"] + s_back, 0.0) * c["sig_in"])) / (2 * norm)
    if c["has_out"]:
        since = max(c["tau_out"] - q.t_release, 0.0)
        norm = sigma_pos + c["v_out"] * c["sig_out"]
        term *= math.exp(-abs(c["x_out"] - (q.x0 - q.w * since)) / (norm + q.w * min(c["sig_out"], since))) / (2 * norm)
    elif v["x"][-1] > q.x0 - q.w * max(v["t"][-1] - q.t_release, 0.0):
        return 0.0
    return term * x_len ** (c["has_in"] + c["has_out"])


@pytest.mark.parametrize("seed", [0, 1])
def test_evidence_with_other_queues_equals_the_likelihood_ratio(seed):
    rng = np.random.default_rng(seed)
    cfg = tiny_config(n_steps=8)
    road = Road(u=12.0, w=5.0, kj=0.2, flow=0.3)
    record = Record("c", 1000.0, 500.0)
    est = tiny_estimates(cfg, seed)
    vehicles, obs = random_vehicles(cfg, record, road, 10, rng)
    for v, vc in zip(vehicles, obs.candidates):            # only the first candidate of a series can lack an entry
        for j, (c, o) in enumerate(zip(v["cands"], vc.candidates)):
            if j > 0 and not c["has_in"]:
                mid = len(v["t"]) // 2
                c.update(has_in=True, tau_b=float(v["t"][mid]), x_b=float(v["x"][mid]), v_in=9.0, sig_in=2.0)
                o.has_in, o.a, o.tau_b, o.x_b, o.v_in = True, 1, c["tau_b"], c["x_b"], c["v_in"]
                o.spread_in = torch.tensor(2.0, dtype=torch.float64)
    others = [QueuePath(x0=520.0, t_onset=980.0, t_release=1040.0, step=10.0,
                        lengths=np.array([0, 50, 100, 150, 150, 150, 100, 50, 0.0]), w=road.w),
              QueuePath(x0=430.0, t_onset=1003.0, t_release=1050.0, step=10.0,
                        lengths=np.array([0, 50, 50, 100, 100, 50, 50, 0.0]), w=road.w)]
    dec = ShockwaveDecoder(cfg)
    with torch.no_grad():
        dec.raw_scale.fill_(float(np.log(np.expm1(1.0))))
        dec.raw_ar_sd.fill_(float(np.log(np.expm1(0.5))))
        prob = dec.prepare(record, road, obs, est, others)
        site, t_rel = dec.release_times(prob)
    par = natural_parameters(dec)
    ref = Reference(cfg, road, record, vehicles, est, par)
    g, gamma, e, share = prob.grid, par["gamma"], ref.e, est.candidate_shares
    sigma_pos, x_len = cfg.decoder.sigma_pos, ref.x_len
    met_by = []
    for v in vehicles:
        met = [(rel[2], q.t_onset, rel, q) for q in others for rel in [relate_path(v["t"], v["x"], q)] if rel]
        met_by.append(sorted(met, key=lambda z: (z[0], z[1])))
    assert sum(bool(m) for m in met_by) >= 5

    def ratio(i, n, ell, ell2, x0, tc, kind):
        v, met = vehicles[i], met_by[i]
        n_c, t_n = len(v["cands"]), ref.time(n)
        omega = [v["pi"][s] / share[bin(s).count("1")] for s in range(1 << n_c)]
        f_old = [[match_term(v, c, z[2], z[3], x_len, sigma_pos) for z in met] for c in v["cands"]]
        if kind == "back":
            place, tie = sum(1 for z in met if z[0] < t_n), any(z[0] == t_n for z in met)
        else:
            place, tie = sum(1 for z in met if z[2][0] == "inside"), False
        s_back = (ell2 - ell) * ref.dl / ref.step
        f_new = []
        for c in v["cands"]:
            if kind == "back" and c["has_in"]:
                back = x0 - ell * ref.dl - s_back * (c["tau_b"] - t_n)
                norm = sigma_pos + c["v_in"] * c["sig_in"]
                phi = math.exp(-abs(c["x_b"] - back) / (sigma_pos + max(c["v_in"] + s_back, 0.0) * c["sig_in"]))
                f_new.append(x_len ** (1 + c["has_out"]) * phi / (2 * norm) * ref.phi_out(v, c, x0, tc))
            elif kind == "inside" and not c["has_in"]:
                f_new.append(x_len ** int(c["has_out"]) * ref.phi_out(v, c, x0, tc))
            else:
                f_new.append(0.0)
        f_all = [row[:place] + [f_new[j]] + row[place:] for j, row in enumerate(f_old)]
        return (likelihood(omega, e, gamma, f_all, n_c, len(met) + 1)
                / likelihood(omega, e, gamma, f_old, n_c, len(met))), tie

    checked = with_other = 0
    with torch.no_grad():
        for n in range(g.n_steps):
            lam = dec.transition_evidence(prob, site, t_rel, n).numpy()
            for p in range(0, site.size, 3):
                x0, tc = float(g.x_cells[site[p]]), float(t_rel[p])
                for ell in range(g.n_len):
                    if ref.ended(n, ell, tc):
                        continue
                    for ki, k in enumerate(g.ks):
                        if not 0 <= ell + k < g.n_len:
                            continue
                        met, inside, admissible = ref.sets(n, ell, ell + k, x0, tc)
                        want, tie = (1.0 if admissible else 0.0), False
                        if admissible:
                            for i, kind in [(i, "back") for i in met] + [(i, "inside") for i in inside]:
                                r, t = ratio(i, n, ell, ell + k, x0, tc, kind)
                                want, tie = want * r, tie or t
                                with_other += bool(met_by[i])
                        if tie:                             # meeting another queue exactly at a step time
                            continue
                        got = np.exp(lam[p, ell, ki]) if lam[p, ell, ki] > -1e29 else 0.0
                        assert got == pytest.approx(want, rel=1e-9, abs=1e-300), (n, p, ell, int(k))
                        checked += 1
    assert checked > 2000 and with_other > 200
