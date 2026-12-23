"""Several records in one window: likelihood of a series with other queues, clusters and their decoding."""
import numpy as np
import pytest
import torch

from chronoloc.cluster import clusters, decode_cluster
from chronoloc.config import Road
from chronoloc.decoder import GantryArrival, Record, ShockwaveDecoder
from chronoloc.evidence import other_cause, place_weights, series_likelihood
from chronoloc.queue_model import QueuePath, relate_path

from helpers import random_vehicles, tiny_config, tiny_estimates


def test_adding_a_queue_follows_eq_s2():
    """l(Q + c) = gamma * l(Q) + (1 - gamma) * sum_j w_j(place) * f_jc for every place of c among the queues of Q."""
    rng = np.random.default_rng(0)
    dt = torch.float64
    for n_c in (1, 2, 3):
        for n_q in (0, 1, 2):
            omega = torch.tensor(rng.random(1 << n_c), dtype=dt)
            gamma = torch.tensor(0.2, dtype=dt)
            e = other_cause(torch.tensor(0.1, dtype=dt), n_c)
            f = [[torch.tensor(rng.random(), dtype=dt) for _ in range(n_q)] for _ in range(n_c)]
            f_new = [torch.tensor(rng.random(), dtype=dt) for _ in range(n_c)]
            base = series_likelihood(omega, e, gamma, f, n_c, n_q)
            weights = place_weights(omega, e, gamma, f, n_c, n_q)
            for place in range(n_q + 1):
                wider = [row[:place] + [f_new[j]] + row[place:] for j, row in enumerate(f)]
                want = series_likelihood(omega, e, gamma, wider, n_c, n_q + 1)
                got = gamma * base + (1 - gamma) * sum(weights[place][j] * f_new[j] for j in range(n_c))
                assert float(got) == pytest.approx(float(want), rel=1e-12)


def test_weights_without_other_queues_are_those_of_eq_12():
    dt = torch.float64
    omega = torch.tensor([0.4, 0.3, 0.2, 0.6], dtype=dt)         # sets {}, {0}, {1}, {0, 1}
    e = other_cause(torch.tensor(0.1, dtype=dt), 2)
    gamma = torch.tensor(0.2, dtype=dt)
    l0 = series_likelihood(omega, e, gamma, [[], []], 2, 0)
    w = place_weights(omega, e, gamma, [[], []], 2, 0)[0]
    assert float(l0) == pytest.approx(float(0.4 * e[0] + 0.5 * e[1] + 0.6 * e[2]))
    assert float(w[0]) == pytest.approx(float(0.3 * e[0] + 0.6 * e[1]))
    assert float(w[1]) == pytest.approx(float(0.2 * e[0] + 0.6 * e[1]))
    assert float(e.sum()) == pytest.approx(1.0)


def test_records_with_overlapping_windows_on_one_roadway_form_a_cluster():
    cfg = tiny_config()
    recs = [Record("a", 1000.0, 500.0, route="R+"), Record("b", 1030.0, 600.0, route="R+"),
            Record("c", 1030.0, 600.0, route="R-"), Record("d", 5000.0, 500.0, route="R+"),
            Record("e", 1060.0, 760.0, route="R+")]
    assert clusters(recs, cfg) == [[0, 1, 4], [2], [3]]          # e overlaps b, which overlaps a


def test_path_relation_to_a_queue():
    q = QueuePath(x0=1000.0, t_onset=100.0, t_release=200.0, step=10.0,
                  lengths=np.array([0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 180, 160, 140.0]), w=5.0)
    t = np.arange(0.0, 300.0)
    free = 20.0 * t - 2500.0                                       # reaches x = 900 at t = 170: meets the back
    assert relate_path(t, free, q)[0] == "back"
    early = 20.0 * t                                               # passes the site before the onset
    assert relate_path(t, early, q) is None
    inside_t = np.arange(150.0, 260.0)
    inside = 950.0 + 0.5 * (inside_t - 150.0)                      # first data point between back and front
    assert relate_path(inside_t, inside, q)[0] == "inside"
    assert q.t_end == pytest.approx(220.0 + 10.0 * (160.0 - 100.0) / (50.0 + 20.0), abs=1e-6)


def test_a_queue_that_no_vehicle_meets_leaves_the_posterior_unchanged():
    cfg = tiny_config(n_steps=8)
    road = Road(u=12.0, w=5.0, kj=0.2, flow=0.3)
    record = Record("c", 1000.0, 500.0, route="R+")
    est = tiny_estimates(cfg)
    _, obs = random_vehicles(cfg, record, road, 6, np.random.default_rng(3))
    dec = ShockwaveDecoder(cfg)
    far = QueuePath(x0=5000.0, t_onset=990.0, t_release=1030.0, step=10.0, lengths=np.array([0, 50, 100, 50.0]),
                    w=road.w)
    with torch.no_grad():
        alone = dec.decode(record, road, obs, est).posterior
        with_far = dec.decode(record, road, obs, est, others=[far]).posterior
    assert np.allclose(alone, with_far, atol=1e-12)


def test_joint_decoding_of_two_records_runs_and_other_queues_change_the_evidence():
    cfg = tiny_config(n_steps=8)
    road = Road(u=12.0, w=5.0, kj=0.2, flow=0.3)
    recs = [Record("a", 1000.0, 500.0, route="R+"), Record("b", 1010.0, 550.0, route="R+")]
    est = tiny_estimates(cfg)
    rng = np.random.default_rng(4)
    obs = [random_vehicles(cfg, r, road, 6, rng)[1] for r in recs]
    dec = ShockwaveDecoder(cfg)
    res = decode_cluster(dec, recs, road, obs, est)
    assert len(res.decoded) == 2 and 1 <= res.sweeps <= cfg.decoder.n_sweeps
    for d in res.decoded:
        assert d.posterior.sum() == pytest.approx(1.0, abs=1e-10)
    # a queue on the paths of the vehicles of record a changes its posterior
    crossing = QueuePath(x0=520.0, t_onset=980.0, t_release=1040.0, step=10.0,
                         lengths=np.array([0, 50, 100, 150, 150, 150, 100, 50, 0.0]), w=road.w)
    with torch.no_grad():
        alone = dec.decode(recs[0], road, obs[0], est).posterior
        beside = dec.decode(recs[0], road, obs[0], est, others=[crossing]).posterior
    assert beside.sum() == pytest.approx(1.0, abs=1e-10)
    assert not np.allclose(alone, beside, atol=1e-9)
    # an arrival of the queue at a gantry enters the decoding of its record only
    grid = res.decoded[0].grid
    gantry = GantryArrival(x=float(grid.x_cells[0] - 60.0), t=float(grid.time(3)), scale=20.0)
    with_gantry = decode_cluster(dec, recs, road, obs, est, gantries=[gantry, None], queues_only=False)
    assert with_gantry.decoded[0].posterior.sum() == pytest.approx(1.0, abs=1e-10)
    if res.queues == with_gantry.queues or all(q is None for q in res.queues + with_gantry.queues):
        assert not np.allclose(res.decoded[0].posterior, with_gantry.decoded[0].posterior, atol=1e-12)


def test_sweeps_take_the_records_in_the_order_of_their_reported_times(monkeypatch):
    cfg = tiny_config(n_steps=8)
    road = Road(u=12.0, w=5.0, kj=0.2, flow=0.3)
    recs = [Record("late", 1020.0, 520.0, route="R+"), Record("early", 1000.0, 500.0, route="R+"),
            Record("middle", 1010.0, 540.0, route="R+")]
    est = tiny_estimates(cfg)
    rng = np.random.default_rng(6)
    obs = [random_vehicles(cfg, r, road, 3, rng)[1] for r in recs]
    dec = ShockwaveDecoder(cfg)
    calls = []
    monkeypatch.setattr(dec, "most_probable_queue", lambda record, *args, **kw: calls.append(record.crash))
    res = decode_cluster(dec, recs, road, obs, est, queues_only=True)
    assert calls[:3] == ["early", "middle", "late"] and res.queues == [None, None, None]
