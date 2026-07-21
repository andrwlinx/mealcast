import numpy as np
import pytest

from mealcast import metrics

Y = [100, 200, 300, 400]
P = [110, 190, 300, 390]  # over, under, exact, under


def test_rmse():
    assert metrics.rmse(Y, P) == pytest.approx(np.sqrt((100 + 100 + 0 + 100) / 4))


def test_mae():
    assert metrics.mae(Y, P) == pytest.approx(30 / 4)


def test_rmsle():
    got = metrics.rmsle([0, 9], [0, 9])
    assert got == 0.0
    with pytest.raises(ValueError):
        metrics.rmsle([-1], [1])


def test_pinball_symmetric_at_half():
    assert metrics.pinball_loss(Y, P, alpha=0.5) == pytest.approx(metrics.mae(Y, P) / 2)


def test_pinball_penalizes_under_more_at_high_alpha():
    under = metrics.pinball_loss([100], [90], alpha=0.7)
    over = metrics.pinball_loss([100], [110], alpha=0.7)
    assert under > over


def test_provisioning_metrics():
    assert metrics.under_provision_rate(Y, P) == pytest.approx(0.5)
    assert metrics.over_provision_rate(Y, P) == pytest.approx(0.25)
    assert metrics.mean_shortfall(Y, P) == pytest.approx((10 + 10) / 4)
    assert metrics.mean_surplus(Y, P) == pytest.approx(10 / 4)


def test_summarize_keys():
    s = metrics.summarize(Y, P)
    assert set(s) == {
        "rmse",
        "mae",
        "rmsle",
        "under_provision_rate",
        "mean_shortfall",
        "mean_surplus",
    }
