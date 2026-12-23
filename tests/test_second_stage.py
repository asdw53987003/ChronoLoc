"""Second stage on a few simulated crashes: what it changes, when it stops and which parameters it keeps."""
import copy
import os
import sys

import numpy as np
import pytest
import torch

from chronoloc import ChronoLoc
from chronoloc import training
from chronoloc.training import holdout_split, select_crash_weight, train_encoder, train_second_stage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "examples"))

import run_example as example  # noqa: E402


@pytest.fixture(scope="module")
def problem():
    """Two simulated crashes with a queue, an encoder after a short first stage and the estimated quantities."""
    seed = 3
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    model = ChronoLoc(example.example_config())
    cases = example.build_cases(example.make_scenes(5, 0, rng), model, rng)
    cases = [c for c in cases if c["queue"] is not None][:2]
    items = [it for c in cases for it in c["items"]]
    train_encoder(model.encoder, items, [], model.cfg, seed, max_epochs=4)
    return model, example.to_training(cases), example.fit_estimates(model, cases)


def flat(model):
    return {f"{part}.{name}": value.clone() for part, state in model.state_dict().items()
            for name, value in state.items()}


def changed(before, after):
    return {name for name in before if not torch.equal(before[name], after[name])}


def test_second_stage_raises_the_criterion_and_changes_only_its_parameters(problem):
    model, crashes, est = problem
    start, before = copy.deepcopy(model.state_dict()), flat(model)
    history = train_second_stage(model, crashes, [], est, seed=0, max_epochs=5)     # criterion on the same crashes
    names = changed(before, flat(model))
    model.load_state_dict(start)
    assert 2 <= len(history) <= 6 and max(history[1:]) > history[0] + 0.1
    allowed = ("encoder.queue_head", "encoder.entry_head", "encoder.exit_head", "encoder.global_layers.layers.2",
               "decoder.")
    assert names and all(n.startswith(allowed) for n in names)
    assert any(n.startswith("decoder.raw_") for n in names)
    assert any(n.startswith("encoder.") for n in names)


def test_second_stage_stops_after_the_patience_and_keeps_the_best_parameters(problem, monkeypatch):
    model, crashes, est = problem
    start, before = copy.deepcopy(model.state_dict()), flat(model)
    patience = model.cfg.training.patience_2

    values = iter([-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0])
    monkeypatch.setattr(training, "holdout_log_posterior", lambda *args, **kw: next(values))
    history = train_second_stage(model, crashes[:1], crashes[1:2], est, seed=0, max_epochs=6)
    assert history == [-1.0, -2.0, -3.0, -4.0][:patience + 1]                      # no epoch improves: stop
    assert not changed(before, flat(model))                                        # parameters before the stage

    values = iter([-3.0, -1.0, -2.0, -2.5, -2.6, -2.7])
    states = []
    monkeypatch.setattr(training, "holdout_log_posterior",
                        lambda m, *args, **kw: (states.append(flat(m)), next(values))[1])
    history = train_second_stage(model, crashes[:1], crashes[1:2], est, seed=0, max_epochs=6)
    assert history == [-3.0, -1.0, -2.0, -2.5, -2.6]
    assert not changed(states[1], flat(model))                                     # parameters of the best epoch
    assert changed(before, flat(model))
    model.load_state_dict(start)


def test_crash_weight_is_chosen_by_the_held_out_criterion(problem, monkeypatch):
    model, crashes, est = problem
    start, before = copy.deepcopy(model.state_dict()), flat(model)
    seen = []

    def fake_stage(m, train, holdout, est_, seed, weight, max_epochs, log):
        seen.append((weight, not changed(before, flat(m))))                       # every value starts from the same state
        with torch.no_grad():
            m.decoder.raw_miss.fill_(float(weight))
        return [-5.0, -abs(weight - 10.0)]

    monkeypatch.setattr(training, "train_second_stage", fake_stage)
    best = select_crash_weight(model, crashes, crashes, est)
    assert [w for w, _ in seen] == list(model.cfg.training.crash_weight_grid) and all(ok for _, ok in seen)
    assert best == 10.0 and float(model.decoder.raw_miss.detach()) == 10.0
    model.load_state_dict(start)


def test_holdout_split_takes_a_share_of_the_clusters():
    rng = np.random.default_rng(0)
    days = [d for d in range(20) for _ in range(2)]
    held = holdout_split(days, 0.15, rng)
    assert len(held) == 3 and held <= set(days)
    assert len(holdout_split([1, 1, 1], 0.15, rng)) == 1
