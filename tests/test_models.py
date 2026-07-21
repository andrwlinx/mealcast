import numpy as np
import pandas as pd
import pytest

from mealcast import synth
from mealcast.calendars import OperatingCalendar
from mealcast.models import (
    DemandForecaster,
    FixedQuotaModel,
    classify_sites,
    make_asymmetric_objective,
)

FAST = {"num_boost_round": 60}


@pytest.fixture(scope="module")
def data():
    return synth.generate(seed=11, start="2023-01-01", end="2023-12-31")


def test_asymmetric_objective_grad_hess():
    obj = make_asymmetric_objective(under_weight=10, over_weight=1)
    y_true = np.array([100.0, 100.0])
    y_pred = np.array([90.0, 110.0])  # under, over
    grad, hess = obj(y_pred, y_true)
    assert grad[0] == pytest.approx(-2 * 10 * 10)  # steep pull upward when under
    assert grad[1] == pytest.approx(2 * 1 * 10)  # gentle pull downward when over
    assert hess[0] == 20 and hess[1] == 2


def test_asymmetric_objective_is_picklable():
    import pickle

    obj = make_asymmetric_objective(5, 2)
    obj2 = pickle.loads(pickle.dumps(obj))
    assert obj2.under_weight == 5 and obj2.over_weight == 2


def test_classify_sites(data):
    history, sites, _ = data
    kinds = classify_sites(history)
    expected = dict(zip(sites["site"], sites["kind"], strict=False))
    assert kinds == expected


def test_classify_sites_short_history_is_fixed():
    h = pd.DataFrame(
        {"date": pd.date_range("2024-01-01", periods=5), "site": "a", "count": [1, 9, 2, 8, 3.0]}
    )
    assert classify_sites(h) == {"a": "fixed"}


def test_fixed_quota_model_per_weekday_median():
    dates = pd.date_range("2024-01-01", periods=28)
    h = pd.DataFrame(
        {
            "date": dates,
            "site": "a",
            "count": [50.0 if d.weekday() == 0 else 20.0 for d in dates],
        }
    )
    m = FixedQuotaModel().fit(h)
    assert m.predict_one("a", pd.Timestamp("2024-02-05")) == 50.0  # Monday
    assert m.predict_one("a", pd.Timestamp("2024-02-06")) == 20.0


def test_forecaster_zero_on_closed_days(data):
    history, _, weather = data
    cal = OperatingCalendar.from_dict({"north_pantry": {"weekdays": ["Mon", "Tue"]}})
    m = DemandForecaster(alpha=0.7, **FAST).fit(
        history[history["site"] == "north_pantry"], calendar=cal, weather=weather
    )
    preds = m.predict(pd.date_range("2024-01-01", periods=7), weather=weather)
    closed = preds[pd.DatetimeIndex(preds["date"]).weekday >= 2]
    assert (closed["forecast"] == 0).all()
    open_days = preds[pd.DatetimeIndex(preds["date"]).weekday < 2]
    assert (open_days["forecast"] > 0).all()


def test_forecaster_fixed_site_uses_median(data):
    history, sites, weather = data
    m = DemandForecaster(alpha=0.7, **FAST).fit(history, weather=weather)
    preds = m.predict(pd.date_range("2024-01-02", periods=1), sites=["harbor_house"])
    # harbor_house is a fixed-quota site around 120/day
    assert preds["forecast"].iloc[0] == pytest.approx(120, abs=3)


def test_forecaster_predictions_reasonable(data):
    history, _, weather = data
    m = DemandForecaster(alpha=0.7, **FAST).fit(history, weather=weather)
    preds = m.predict(pd.date_range("2024-01-01", periods=14), sites=["downtown_kitchen"])
    vals = preds.loc[preds["forecast"] > 0, "forecast"]
    hist_mean = history.loc[history["site"] == "downtown_kitchen", "count"].mean()
    assert vals.between(hist_mean * 0.5, hist_mean * 2).all()


def test_higher_alpha_predicts_higher(data):
    history, _, weather = data
    dates = pd.date_range("2024-01-01", periods=14)
    lo = DemandForecaster(alpha=0.5, **FAST).fit(history, weather=weather).predict(dates)
    hi = DemandForecaster(alpha=0.9, **FAST).fit(history, weather=weather).predict(dates)
    assert hi["forecast"].sum() > lo["forecast"].sum()


def test_save_load_roundtrip(tmp_path, data):
    history, _, weather = data
    obj = make_asymmetric_objective(10, 1)
    m = DemandForecaster(objective=obj, **FAST).fit(history, weather=weather)
    dates = pd.date_range("2024-01-01", periods=7)
    before = m.predict(dates)
    path = tmp_path / "model.mealcast"
    m.save(path)
    m2 = DemandForecaster.load(path)
    after = m2.predict(dates)
    pd.testing.assert_frame_equal(before, after)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        DemandForecaster().predict([pd.Timestamp("2024-01-01")])


def test_predict_is_repeatable(data):
    history, _, weather = data
    m = DemandForecaster(alpha=0.7, **FAST).fit(history, weather=weather)
    dates = pd.date_range("2024-01-01", periods=10)
    p1 = m.predict(dates)
    p2 = m.predict(dates)
    pd.testing.assert_frame_equal(p1, p2)
