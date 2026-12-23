import numpy as np
import pytest

from chronoloc import metrics


def test_accuracy_measures():
    t_true, x_true = np.zeros(4), np.zeros(4)
    t_est, x_est = np.array([10.0, -50.0, 200.0, 400.0]), np.array([20.0, 150.0, -30.0, 90.0])
    s = metrics.summary(t_est, x_est, t_true, x_true)
    assert s["time_error_s"] == pytest.approx(125.0) and s["position_error_m"] == pytest.approx(60.0)
    assert s["both_share"] == pytest.approx(0.25) and s["large_time_error_share"] == pytest.approx(0.25)
    assert metrics.coverage([0, 0, 0], [1, 1, 1], [0.5, 2.0, 1.0]) == pytest.approx(2 / 3)
    assert metrics.median_half_width([0, 0], [2, 6]) == pytest.approx(2.0)
    share = metrics.recovered_share([0, 0, 1, 1], [0, 1, 0, 1])
    assert share == {"time": 0.5, "position": 0.5, "both": 0.25}
    assert metrics.calibrated_share([0, 0, 1], [0, 0, 0], [100, 400, 100], [50, 50, 50], 300, 250) == pytest.approx(1 / 3)


def test_cluster_bootstrap_keeps_the_cases_of_a_cluster_together():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(40), 6)                    # six draws of each crash stay together
    effect = np.repeat(rng.normal(0, 1, 40), 6)
    a = np.abs(effect + rng.normal(0, 0.05, 240))
    seen = []
    est, lo, hi = metrics.cluster_bootstrap(lambda idx: (seen.append(idx), float(np.median(a[idx])))[1], clusters, 50)
    assert lo <= est <= hi
    for idx in seen[:-1]:
        counts = np.bincount(clusters[idx], minlength=40)
        assert np.all(counts % 6 == 0)
    naive = np.std([np.median(rng.choice(a, 240)) for _ in range(300)])
    clustered = np.std([float(np.median(a[np.concatenate([np.flatnonzero(clusters == c)
                                                         for c in rng.integers(0, 40, 40)])])) for _ in range(300)])
    assert clustered > 1.5 * naive


def test_median_difference_and_holm():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 10, 200), rng.normal(0, 30, 200)
    est, lo, hi = metrics.median_difference(a, b, np.arange(200) // 2, 500)
    assert est < 0 and hi < 0
    assert list(metrics.holm([0.001, 0.04, 0.03, 0.2])) == [True, False, False, False]
    assert list(metrics.holm([0.001, 0.012, 0.02, 0.2])) == [True, True, True, False]
    days = np.arange(200) // 2
    assert metrics.bootstrap_p_value(a, b, days, 500) == pytest.approx(2 / 501)      # no resample at or above zero
    assert metrics.bootstrap_p_value(a, a, days, 200) == 1.0
    same = metrics.bootstrap_p_value(a, rng.normal(0, 10, 200), days, 500)
    assert 0.05 < same <= 1.0


def test_thinned_samples_of_one_draw_are_nested():
    from chronoloc.trajectory import Series, thin

    rng = np.random.default_rng(0)
    series = [Series.from_points(i, np.arange(5.0), np.arange(5.0) * 20.0, np.full(5, 20.0)) for i in range(400)]
    uniforms = {s.vehicle: rng.random() for s in series}
    kept = {share: {s.vehicle for s in thin(series, share, rng, uniforms)} for share in (0.1, 0.3, 0.6)}
    assert kept[0.1] <= kept[0.3] <= kept[0.6]
    assert abs(len(kept[0.3]) / 400 - 0.3) < 0.08
    assert 0 < len(thin(series, 0.5, rng)) < 400
