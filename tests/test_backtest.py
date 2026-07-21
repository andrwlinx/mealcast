import pandas as pd
import pytest

from mealcast import synth
from mealcast.backtest import (
    rolling_origin_backtest,
    seasonal_naive_forecast,
    summary_table,
    to_markdown,
)
from mealcast.models import DemandForecaster


class SpyModel:
    """Records what it was trained/asked on; predicts a constant."""

    calls: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def __init__(self):
        self._train_max = None

    def fit(self, history, calendar=None, weather=None):
        self._train_max = history["date"].max()
        return self

    def predict(self, dates, sites=None, weather=None):
        dates = list(dates)
        SpyModel.calls.append((self._train_max, min(dates)))
        rows = [{"date": d, "site": s, "forecast": 100.0} for d in dates for s in sites]
        return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def history():
    h, _, _ = synth.generate(seed=5, start="2023-01-01", end="2023-12-31")
    return h


def test_folds_are_strictly_temporal(history):
    SpyModel.calls = []
    results = rolling_origin_backtest(
        history, {"spy": SpyModel}, n_folds=4, horizon=14, include_naive=False
    )
    assert len(SpyModel.calls) == 4
    for train_max, test_min in SpyModel.calls:
        assert train_max < test_min  # never trains on the test window
    assert len(results) == 4
    # windows tile backwards from the last date without overlap
    starts = sorted(results["test_start"])
    assert all((b - a).days == 14 for a, b in zip(starts, starts[1:], strict=False))


def test_insufficient_history_raises(history):
    small = history[history["date"] < "2023-02-01"]
    with pytest.raises(ValueError, match="not enough history"):
        rolling_origin_backtest(small, {"spy": SpyModel}, n_folds=8, horizon=28)


def test_seasonal_naive_uses_last_same_weekday():
    train = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-08"]),  # Mondays
            "site": "a",
            "count": [100.0, 120.0],
        }
    )
    test = pd.DataFrame({"date": [pd.Timestamp("2024-01-15")], "site": ["a"], "count": [0.0]})
    got = seasonal_naive_forecast(train, test)
    assert got.iloc[0] == 120.0


def test_backtest_with_real_model_beats_nothing(history):
    results = rolling_origin_backtest(
        history,
        {"q0.7": lambda: DemandForecaster(alpha=0.7, num_boost_round=60)},
        n_folds=2,
        horizon=14,
    )
    assert set(results["model"]) == {"seasonal_naive", "q0.7"}
    assert (results["rmse"] > 0).all()
    summary = summary_table(results)
    assert summary.shape[0] == 2
    md = to_markdown(results)
    assert md.startswith("| model |")
    assert "q0.7" in md
