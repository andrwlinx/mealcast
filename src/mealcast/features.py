"""Leakage-free feature engineering with closed-day-aware lags.

Design notes
------------
Lag features carry site identity, so one site-agnostic model can serve every
site. The subtlety is closures: a Tue/Thu-only pantry's "previous count" on
Thursday is Tuesday's number — two days stale — and after a holiday week it
may be much staler. Feeding a raw ``shift(1)`` across those gaps teaches the
model that stale values are fresh. Instead:

- ``prev_count`` uses the previous *open* day's count only when that day was
  exactly yesterday; after a gap it falls back to the rolling mean, which is a
  far better proxy for "current level" than a stale point value.
- ``days_since_open`` exposes the gap length so the model can learn
  reopening effects (e.g. Monday after a closed weekend).

Everything is shift-based: the feature row for date *d* only ever sees counts
strictly before *d*.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "day_of_week",
    "is_weekend",
    "day_from_month_end",
    "month",
    "prev_count",
    "rolling_mean",
    "days_since_open",
    "is_extreme_weather",
]

DEFAULT_ROLLING_WINDOW = 15


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic calendar features derived from the ``date`` column."""
    out = df.copy()
    dt = pd.DatetimeIndex(out["date"])
    out["day_of_week"] = dt.weekday
    out["is_weekend"] = (dt.weekday >= 5).astype(int)
    out["day_from_month_end"] = dt.days_in_month - dt.day
    out["month"] = dt.month
    return out


def _merge_weather(df: pd.DataFrame, weather: pd.DataFrame | None) -> pd.DataFrame:
    out = df.copy()
    if weather is None:
        out["is_extreme_weather"] = 0
        return out
    wx = weather[["site", "date", "is_extreme_weather"]].copy()
    wx["date"] = pd.to_datetime(wx["date"]).dt.normalize()
    out = out.merge(wx, on=["site", "date"], how="left")
    out["is_extreme_weather"] = out["is_extreme_weather"].fillna(0).astype(int)
    return out


def build_training_frame(
    history: pd.DataFrame,
    weather: pd.DataFrame | None = None,
    rolling_window: int = DEFAULT_ROLLING_WINDOW,
) -> pd.DataFrame:
    """Build a leakage-free training frame from a canonical history.

    Returns a frame with ``date``, ``site``, all ``FEATURE_COLUMNS`` and the
    target ``count``. Rows with no prior observation for their site (each
    site's first day) are dropped.
    """
    parts = []
    for _, grp in history.groupby("site", sort=False):
        g = grp.sort_values("date").reset_index(drop=True)
        prev_raw = g["count"].shift(1)
        rolling = g["count"].shift(1).rolling(rolling_window, min_periods=1).mean()
        gap = (g["date"] - g["date"].shift(1)).dt.days
        # closed-day-aware lag: raw yesterday only if yesterday was open
        g["prev_count"] = np.where(gap == 1, prev_raw, rolling)
        g["rolling_mean"] = rolling
        g["days_since_open"] = gap
        parts.append(g.iloc[1:])  # first row has no lag info
    out = pd.concat(parts, ignore_index=True)
    out = add_calendar_features(out)
    out = _merge_weather(out, weather)
    return out[["date", "site", *FEATURE_COLUMNS, "count"]]


def compute_lags(
    records: list[tuple[pd.Timestamp, float]],
    date: pd.Timestamp,
    rolling_window: int = DEFAULT_ROLLING_WINDOW,
) -> tuple[float, float, float]:
    """Compute (prev_count, rolling_mean, days_since_open) at prediction time.

    ``records`` is the site's (date, count) history sorted ascending — real
    actuals and/or previously fed-back forecasts. Only entries strictly
    before ``date`` are used. With no prior records, lags are NaN (LightGBM
    handles missing values natively).
    """
    prior = [(d, c) for d, c in records if d < date]
    if not prior:
        return float("nan"), float("nan"), float("nan")
    recent = prior[-rolling_window:]
    rolling_mean = float(np.mean([c for _, c in recent]))
    last_date, last_count = prior[-1]
    gap = float((date - last_date).days)
    prev_count = float(last_count) if gap == 1 else rolling_mean
    return prev_count, rolling_mean, gap


def build_prediction_row(
    site: str,
    date: pd.Timestamp,
    records: list[tuple[pd.Timestamp, float]],
    is_extreme_weather: int = 0,
    rolling_window: int = DEFAULT_ROLLING_WINDOW,
) -> dict:
    """Build one feature row for (site, date) from a running record list."""
    prev_count, rolling_mean, gap = compute_lags(records, date, rolling_window)
    return {
        "day_of_week": date.weekday(),
        "is_weekend": int(date.weekday() >= 5),
        "day_from_month_end": date.days_in_month - date.day,
        "month": date.month,
        "prev_count": prev_count,
        "rolling_mean": rolling_mean,
        "days_since_open": gap,
        "is_extreme_weather": int(is_extreme_weather),
    }
