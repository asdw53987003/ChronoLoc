"""Intervals, recoverability decision and split conformal calibration."""
import numpy as np
import pytest

from chronoloc.calibration import (Calibrator, calibrated_level, cluster_folds, fold_roles, min_group_size,
                                   required_rank)
from chronoloc.config import OutputConfig
from chronoloc.output import interval, level_of, median, outputs, ranking


def random_distribution(rng):
    n = int(rng.integers(1, 12))
    mass = rng.random(n) ** 3
    if n > 1 and rng.random() < 0.3:
        mass[rng.integers(0, n)] = 0.0
    if n > 2 and rng.random() < 0.3:
        mass[1] = mass[0]
    if mass.sum() == 0:
        mass[0] = 1.0
    return mass, 3.0 + 2.0 * np.arange(n + 1)


def test_interval_grows_with_the_level_and_matches_the_level_of_a_value():
    rng = np.random.default_rng(0)
    for _ in range(300):
        mass, edges = random_distribution(rng)
        prev = (np.inf, -np.inf)
        for level in np.linspace(0, 1, 41):
            lo, hi = interval(mass, edges, level)
            assert lo <= prev[0] + 1e-9 and hi >= prev[1] - 1e-9
            prev = (lo, hi)
        assert interval(mass, edges, 1.0) == (edges[0], edges[-1])
        value = rng.uniform(edges[0], edges[-1])
        level = level_of(mass, edges, value)
        lo, hi = interval(mass, edges, min(level + 1e-9, 1.0))
        assert lo - 1e-6 <= value <= hi + 1e-6
        if level > 1e-6:
            lo, hi = interval(mass, edges, level - 1e-6)
            assert not (lo + 1e-4 < value < hi - 1e-4)
    assert level_of(np.ones(3), np.arange(4.0), 7.0) == np.inf


def test_ranking_breaks_ties_by_distance_from_the_median_then_by_order():
    mass = np.array([0.1, 0.2, 0.2, 0.2, 0.3])
    edges = np.arange(6.0)
    assert median(mass, edges) == pytest.approx(3.0)
    assert list(ranking(mass, edges)) == [4, 2, 3, 1, 0]


def test_interval_contains_the_selected_cells_and_interpolates_the_last_one():
    mass = np.array([0.05, 0.15, 0.5, 0.2, 0.1])
    edges = np.arange(6.0)
    # level 0.6: cells 2 (V = 0) and 3 (V = 0.5) are selected; half of cell 3 is needed
    assert interval(mass, edges, 0.6) == pytest.approx((2.0, 3.5))
    # level 0.25: only cell 2, of which half is needed; both bounds move inward
    assert interval(mass, edges, 0.25) == pytest.approx((2.25, 2.75))


def test_decision_compares_the_half_width_before_calibration_with_the_precision():
    cfg = OutputConfig(alpha=0.1, precision_t=30.0, precision_x=30.0)
    t_edges, x_edges = 10.0 * np.arange(13), 25.0 * np.arange(9)
    narrow = np.zeros((12, 8))
    narrow[5, 3] = 1.0
    prior = np.full((12, 8), 1.0 / 96)
    time, position = outputs(narrow, prior, t_edges, x_edges, cfg)
    assert time.not_recovered == 0 and position.not_recovered == 0
    assert time.output == time.estimate == pytest.approx(55.0)
    time, position = outputs(prior, prior, t_edges, x_edges, cfg)
    assert time.not_recovered == 1 and position.not_recovered == 1
    assert time.output == time.record_only == pytest.approx(60.0)
    assert time.calibrated(np.inf) == (0.0, 120.0)


def test_rank_of_the_calibrated_level():
    assert required_rank(9, 0.1) == 9 and required_rank(19, 0.1) == 18 and required_rank(50, 0.1) == 46
    assert min_group_size(0.1) == 9
    levels = np.array([0.5, 0.1, 0.9, 0.3, 0.7, 0.2, 0.4, 0.6, 0.8])
    assert calibrated_level(levels, range(9), 0.1) == 0.9          # the ninth smallest of nine
    assert calibrated_level(levels[:8], range(8), 0.1) == np.inf   # the rank exceeds the number of crashes
    twenty = np.linspace(0.05, 1.0, 20)
    assert calibrated_level(twenty, range(20), 0.1) == pytest.approx(twenty[18])      # ceil(21 * 0.9) = 19
    with_outside = np.concatenate([np.linspace(0.1, 0.8, 8), [np.inf]])
    assert calibrated_level(with_outside, range(9), 0.1) == np.inf  # a value outside the window is not covered


def test_draws_of_a_crash_share_one_unit_of_weight():
    # crash "a" has three draws; n_cal counts crashes: rank = ceil(4 * 0.6) = 3
    assert calibrated_level([0.1, 0.2, 0.3, 0.5, 0.6], ["a", "a", "a", "b", "c"], 0.4) == 0.6
    # one draw per crash reduces to Eq. (25)
    assert calibrated_level([0.3, 0.5, 0.6], ["a", "b", "c"], 0.4) == 0.6
    # the weighted count must reach the rank: two crashes with two draws each, rank = ceil(3 * 0.5) = 2
    assert calibrated_level([0.1, 0.4, 0.2, 0.3], ["a", "a", "b", "b"], 0.5) == 0.4


def test_coverage_of_calibrated_levels_on_exchangeable_cases():
    rng = np.random.default_rng(1)
    alpha, n, hits, trials = 0.1, 30, 0, 4000
    for _ in range(trials):
        levels = rng.random(n + 1)                    # the level of a covered value is uniform if calibrated
        hits += levels[-1] <= calibrated_level(levels[:-1], range(n), alpha)
    assert hits / trials >= 1 - alpha - 0.015
    assert hits / trials <= 1 - alpha + 1.0 / (n + 1) + 0.015


def test_small_groups_are_merged_with_a_neighboring_rate():
    cal = Calibrator(0.1, rates=[0.08, 0.04])
    for i in range(12):
        cal.add(0.08, "time", 0, 0.05 * i, f"c{i}")
    for i in range(4):
        cal.add(0.04, "time", 0, 0.9, f"c{i}")
    cal.fit()
    assert cal.merged == {(0.04, "time", 0): (0.08, "time", 0)}
    # twelve crashes after the merge; the four with a case at each rate carry half a unit per case
    assert cal.level(0.04, "time", 0) == pytest.approx(0.9)
    assert cal.level(0.08, "time", 0) == pytest.approx(0.55)       # 11th smallest of 12
    assert cal.level(0.04, "position", 1) == np.inf                # no calibration crashes: whole window


def test_each_group_takes_one_crash_from_each_cluster():
    cal = Calibrator(0.1)
    clusters_of = {"a1": "a", "a2": "a", "b1": "b", "c1": "c", "c2": "c", "c3": "c"}
    for crash, cluster in clusters_of.items():
        for draw in range(2):                                      # two draws of every crash stay together
            cal.add(0.04, "time", 0, 0.1 * draw, crash, cluster)
        cal.add(0.04, "position", int(crash in ("a1", "c1")), 0.5, crash, cluster)
    cal.fit(np.random.default_rng(0))
    sizes = cal.group_sizes()
    assert sizes[(0.04, "time", 0)] == 3                           # one crash of each of the three clusters
    assert sizes[(0.04, "position", 1)] == 2 and sizes[(0.04, "position", 0)] == 3   # drawn within each group
    kept = {crash for _, crash in cal._kept[(0.04, "time", 0)]}
    assert len(kept & {"a1", "a2"}) == 1 and "b1" in kept and len(kept & {"c1", "c2", "c3"}) == 1
    assert len(cal._kept[(0.04, "time", 0)]) == 6                  # both draws of the three crashes


def test_a_group_without_calibration_crashes_is_merged_as_well():
    cal = Calibrator(0.1, rates=[0.08, 0.04, 0.01])
    for i in range(12):
        cal.add(0.04, "time", 1, 0.05 * i, f"c{i}")
    cal.fit()
    assert cal.merged[(0.08, "time", 1)] == (0.04, "time", 1) and cal.merged[(0.01, "time", 1)] == (0.04, "time", 1)
    assert cal.level(0.08, "time", 1) == cal.level(0.04, "time", 1) == pytest.approx(0.55)


def test_folds_keep_clusters_together():
    clusters_of = ["a", "a", "b", "c", "c", "c", "d", "e", "f", "g", "h", "h"]
    folds = cluster_folds(clusters_of, 5, seed=1)
    for c in set(clusters_of):
        assert len({folds[i] for i, k in enumerate(clusters_of) if k == c}) == 1
    assert set(folds) == set(range(5))
    roles = fold_roles(4)
    assert roles == {"test": [4], "calibration": [0], "training": [1, 2, 3]}
