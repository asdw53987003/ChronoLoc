import numpy as np
import torch

from chronoloc.config import EncoderConfig
from chronoloc.encoder import Batch, TrajectoryEncoder, encode
from chronoloc.trajectory import Series


def make_series(n, seed, slow=False):
    rng = np.random.default_rng(seed)
    v = np.full(n, 25.0)
    if slow:
        v[n // 3: 2 * n // 3] = 2.0
    v = np.clip(v + rng.normal(0, 0.3, n), 0, None)
    x = np.cumsum(v)
    keep = rng.random(n) > 0.1
    keep[0] = keep[-1] = True
    return Series.from_points(seed, 100 + np.arange(n)[keep], x[keep], v[keep])


def test_parameter_count_follows_from_the_settings():
    cfg = EncoderConfig()
    d, f = cfg.width, cfg.ff_width
    attention = 4 * d * d + 4 * d                       # query, key, value and output projections with biases
    layer = attention + (d * f + f) + (f * d + d) + 2 * (2 * d)
    want = (3 * d + d) + (d * d + d) + d + cfg.n_layers * layer + attention + (2 * d + 1) + 2 * (3 * d + 1)
    assert TrajectoryEncoder(cfg).n_parameters() == want


def test_scores_respect_missing_seconds_and_the_scoring_set():
    cfg = EncoderConfig()
    enc = TrajectoryEncoder(cfg).eval()
    series = [make_series(37, 1), make_series(200, 2, slow=True)]
    with torch.no_grad():
        out = encode(enc, series)
    for s, (xi, eta_in, eta_out) in zip(series, out):
        assert xi.shape == (s.n_seconds,)
        has = torch.as_tensor(s.has)
        scored = torch.as_tensor(s.scoring_set(cfg))
        assert torch.all(xi[~has] == 0.0)
        assert torch.all(torch.isinf(eta_in[~scored])) and torch.all(torch.isfinite(eta_in[scored]))
        assert torch.all(torch.isinf(eta_out[~scored])) and torch.all(torch.isfinite(eta_out[scored]))
        assert not scored[~has].any()
    assert series[1].scoring_set(cfg).any() and not series[0].scoring_set(cfg).all()


def test_padding_does_not_change_the_scores():
    cfg = EncoderConfig()
    enc = TrajectoryEncoder(cfg).eval()
    a, b = make_series(61, 3, slow=True), make_series(240, 4, slow=True)
    with torch.no_grad():
        alone = encode(enc, [a])[0]
        both = encode(enc, [a, b])[0]
    for x, y in zip(alone, both):
        fin = torch.isfinite(x)
        assert torch.equal(fin, torch.isfinite(y))
        assert torch.allclose(x[fin], y[fin], atol=1e-4)


def test_features_and_units():
    cfg = EncoderConfig()
    s = make_series(50, 5)
    g = s.features(cfg)
    assert g.shape == (s.n_seconds, 3)
    assert np.all(g[~s.has] == 0.0) and g[0, 1] == 0.0
    b = Batch([s], cfg)
    assert b.features.shape[1] % cfg.unit_len == 0
    assert b.unit_time.shape[1] == b.features.shape[1] // cfg.unit_len
