"""Two training stages on small problems."""
import numpy as np
import pytest
import torch

from chronoloc.config import Config, EncoderConfig, Road, TrainingConfig
from chronoloc.decoder import Record, ShockwaveDecoder
from chronoloc.encoder import TrajectoryEncoder
from chronoloc.labels import label_series
from chronoloc.queue_model import QueuePath
from chronoloc.training import (LabeledSeries, TrainingCrash, crash_term, passage_loss_mean, train_encoder,
                                verified_cell)
from chronoloc.trajectory import Series

from helpers import random_vehicles, tiny_config, tiny_estimates


def test_two_pass_gradient_equals_the_gradient_of_the_full_graph():
    cfg = tiny_config(n_steps=8)
    road = Road(u=12.0, w=5.0, kj=0.2, flow=0.3)
    record = Record("c", 1000.0, 500.0)
    est = tiny_estimates(cfg)
    _, obs = random_vehicles(cfg, record, road, 8, np.random.default_rng(1))
    for vc in obs.candidates:                              # leaves that stand for the output of the encoder
        vc.log_weights = vc.log_weights.clone().requires_grad_(True)
        for c in vc.candidates:
            for name in ("spread_in", "spread_out"):
                if getattr(c, name) is not None:
                    setattr(c, name, getattr(c, name).clone().requires_grad_(True))
    leaves = [vc.log_weights for vc in obs.candidates] + [getattr(c, n) for vc in obs.candidates
                                                         for c in vc.candidates for n in ("spread_in", "spread_out")
                                                         if getattr(c, n) is not None]
    dec = ShockwaveDecoder(cfg)
    with torch.no_grad():
        dec.raw_ar_sd.fill_(float(np.log(np.expm1(0.5))))
        dec.raw_scale.fill_(float(np.log(np.expm1(1.3))))
    crash = TrainingCrash(record, 995.0, 510.0, [], road)
    # full graph
    prob = dec.prepare(record, road, obs, est)
    site, t_rel = dec.release_times(prob)
    log_gamma = dec.all_pairs(prob, site, t_rel)
    log_post = dec.assemble(prob, site, t_rel, log_gamma)[0]
    cell = verified_cell(prob.grid, crash.t_true, crash.x_true)
    loss = -log_post[cell]
    params = list(dec.parameters())
    want = torch.autograd.grad(loss, params + leaves, allow_unused=True)
    # two passes
    for p in params + leaves:
        p.grad = None
    value = crash_term(dec, crash, obs, est, weight=2.5, max_pairs=7)
    want = [None if g is None else 2.5 * g for g in want]      # the gradient carries the weight of the crash term
    assert value == pytest.approx(float(loss.detach()), rel=1e-10)
    checked = 0
    for p, g in zip(params + leaves, want):
        if g is None:
            assert p.grad is None or float(p.grad.abs().sum()) == 0.0
            continue
        assert torch.allclose(p.grad, g, rtol=1e-6, atol=1e-10), (p.grad, g)
        checked += int(float(g.abs().sum()) > 0)
    assert checked >= 6
    assert crash_term(dec, TrainingCrash(record, 9999.0, 510.0, [], road), obs, est) is None   # outside the window


def example_items(n, seed):
    """Series that pass one verified queue or travel freely, with their labels."""
    rng = np.random.default_rng(seed)
    cfg = EncoderConfig()
    queue = QueuePath(x0=3000.0, t_onset=100.0, t_release=400.0, step=10.0,
                      lengths=np.concatenate([np.arange(0, 620, 20.0), np.arange(600, -1, -60.0)]), w=5.0)
    items = []
    for i in range(n):
        t = np.arange(0.0, 420.0)
        start = rng.uniform(-9000, 1500)
        x, pos = np.empty(t.size), start
        for k, tk in enumerate(t):
            x[k] = pos
            inside = queue.t_onset <= tk <= queue.t_end and queue.back(tk) <= pos <= queue.front(tk)
            pos += 2.0 if inside else 25.0
        ok = (x >= 1500) & (x <= 3300)
        if ok.sum() < 30:
            continue
        x = np.convolve(np.concatenate([np.full(3, x[0]), x, np.full(3, x[-1])]), np.ones(7) / 7, mode="valid")
        s = Series.from_points(i, t[ok], x[ok], np.gradient(x)[ok] + rng.normal(0, 0.2, ok.sum()))
        labeled, masked = label_series(s, [queue], cfg)
        items.append(LabeledSeries(s, labeled, masked))
    return items


def test_first_stage_reduces_the_passage_loss():
    torch.manual_seed(0)
    items = example_items(60, 0)
    assert sum(1 for it in items if it.passages) >= 5
    for it in items:
        for a, b in it.passages:                           # labeled entries and exits lie in B_i
            scored = it.series.scoring_set(EncoderConfig())
            assert a == 0 or scored[a]
            assert b == it.series.n_seconds or scored[b]
    cfg = Config(encoder=EncoderConfig(width=16, n_layers=1, n_heads=2, ff_width=32, dropout=0.0),
                 training=TrainingConfig(batch_series=16, lr_encoder=3e-3))
    enc = TrajectoryEncoder(cfg.encoder)
    before = passage_loss_mean(enc, items)
    history = train_encoder(enc, items[:45], items[45:], cfg, seed=0, max_epochs=6)
    assert passage_loss_mean(enc, items) < 0.5 * before
    assert len(history) <= 6 and min(history) == pytest.approx(passage_loss_mean(enc, items[45:]), rel=1e-5)


def test_second_stage_updates_only_the_heads_and_the_last_global_layer():
    enc = TrajectoryEncoder(EncoderConfig())
    chosen = {id(p) for p in enc.second_stage_parameters()}
    names = {n for n, p in enc.named_parameters() if id(p) in chosen}
    assert all(n.startswith(("queue_head", "entry_head", "exit_head", "global_layers.layers.2")) for n in names)
    assert any(n.startswith("global_layers.layers.2") for n in names)
    assert not any(n.startswith(("embed", "unit_", "local", "global_layers.layers.0")) for n in names)
