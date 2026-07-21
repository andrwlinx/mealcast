import numpy as np
import pandas as pd

from mealcast.features import (
    FEATURE_COLUMNS,
    build_prediction_row,
    build_training_frame,
    compute_lags,
)


def _weekday_history(counts_by_date: dict[str, float]) -> pd.DataFrame:
    rows = [
        {"date": pd.Timestamp(d), "site": "a", "count": float(c)} for d, c in counts_by_date.items()
    ]
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def test_prev_count_uses_raw_value_after_open_day():
    # Tue follows Mon directly -> raw Monday count
    h = _weekday_history({"2024-01-01": 100, "2024-01-02": 120, "2024-01-03": 90})
    frame = build_training_frame(h)
    tue = frame[frame["date"] == "2024-01-02"].iloc[0]
    assert tue["prev_count"] == 100
    assert tue["days_since_open"] == 1


def test_prev_count_falls_back_to_rolling_mean_after_closure_gap():
    # Mon-Fri site: Monday's "previous day" is Friday (gap=3) -> rolling mean,
    # not Friday's raw (possibly unusual) value.
    h = _weekday_history(
        {
            "2024-01-01": 100,  # Mon
            "2024-01-02": 110,  # Tue
            "2024-01-03": 105,  # Wed
            "2024-01-04": 95,  # Thu
            "2024-01-05": 300,  # Fri (spike)
            "2024-01-08": 102,  # Mon after weekend
        }
    )
    frame = build_training_frame(h)
    mon = frame[frame["date"] == "2024-01-08"].iloc[0]
    expected_mean = np.mean([100, 110, 105, 95, 300])
    assert mon["prev_count"] == expected_mean  # not 300
    assert mon["days_since_open"] == 3


def test_no_leakage_features_only_use_past():
    dates = pd.date_range("2024-01-01", periods=60)
    rng = np.random.default_rng(0)
    h = pd.DataFrame({"date": dates, "site": "a", "count": rng.integers(50, 150, 60).astype(float)})
    cutoff = pd.Timestamp("2024-02-01")

    frame_full = build_training_frame(h)
    h_perturbed = h.copy()
    h_perturbed.loc[h_perturbed["date"] >= cutoff, "count"] *= 10
    frame_perturbed = build_training_frame(h_perturbed)

    before = frame_full[frame_full["date"] <= cutoff].reset_index(drop=True)
    before_p = frame_perturbed[frame_perturbed["date"] <= cutoff].reset_index(drop=True)
    # feature rows for date d depend only on data strictly before d
    pd.testing.assert_frame_equal(before[FEATURE_COLUMNS], before_p[FEATURE_COLUMNS])


def test_first_row_per_site_dropped():
    h = _weekday_history({"2024-01-01": 100, "2024-01-02": 120})
    frame = build_training_frame(h)
    assert len(frame) == 1
    assert frame["date"].iloc[0] == pd.Timestamp("2024-01-02")


def test_calendar_features():
    h = _weekday_history({"2024-01-30": 10, "2024-01-31": 20})
    frame = build_training_frame(h)
    row = frame.iloc[0]  # 2024-01-31, a Wednesday
    assert row["day_of_week"] == 2
    assert row["is_weekend"] == 0
    assert row["day_from_month_end"] == 0
    assert row["month"] == 1


def test_compute_lags_matches_training_frame():
    h = _weekday_history(
        {"2024-01-01": 100, "2024-01-02": 110, "2024-01-03": 105, "2024-01-05": 95}
    )
    records = list(zip(h["date"], h["count"], strict=False))
    prev, roll, gap = compute_lags(records, pd.Timestamp("2024-01-06"))
    assert prev == 95  # gap of exactly 1 day
    assert roll == np.mean([100, 110, 105, 95])
    assert gap == 1
    prev2, roll2, gap2 = compute_lags(records, pd.Timestamp("2024-01-08"))
    assert gap2 == 3
    assert prev2 == roll2  # gap -> rolling-mean fallback


def test_compute_lags_empty_history_gives_nan():
    prev, roll, gap = compute_lags([], pd.Timestamp("2024-01-01"))
    assert np.isnan(prev) and np.isnan(roll) and np.isnan(gap)


def test_prediction_row_ignores_future_records():
    records = [
        (pd.Timestamp("2024-01-01"), 100.0),
        (pd.Timestamp("2024-01-10"), 999.0),  # future relative to target
    ]
    row = build_prediction_row("a", pd.Timestamp("2024-01-02"), records)
    assert row["prev_count"] == 100.0


def test_weather_merge():
    h = _weekday_history({"2024-01-01": 100, "2024-01-02": 120})
    wx = pd.DataFrame(
        {"site": ["a"], "date": [pd.Timestamp("2024-01-02")], "is_extreme_weather": [1]}
    )
    frame = build_training_frame(h, weather=wx)
    assert frame[frame["date"] == "2024-01-02"]["is_extreme_weather"].iloc[0] == 1
