"""Rolling-origin (expanding-window) backtesting.

Random train/test splits leak the future into the past and flatter every
model. This module evaluates the way the system is actually used: train on
everything up to a cutoff, forecast the next ``horizon`` days recursively
(predictions feed the lag features — no peeking at test-window actuals),
score against actuals, slide the origin forward, repeat.

A seasonal-naive baseline (most recent observed count for the same site and
weekday before the cutoff) is included by default; a model that cannot beat
it is not earning its complexity.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from .calendars import OperatingCalendar
from .metrics import summarize

METRIC_ORDER = [
    "rmse",
    "mae",
    "rmsle",
    "under_provision_rate",
    "mean_shortfall",
    "mean_surplus",
]


def seasonal_naive_forecast(train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    """Most recent same-weekday observation per site, strictly before the cutoff."""
    t = train.copy()
    t["weekday"] = pd.DatetimeIndex(t["date"]).weekday
    last = t.sort_values("date").groupby(["site", "weekday"])["count"].last().to_dict()
    site_last = t.sort_values("date").groupby("site")["count"].last().to_dict()
    weekdays = pd.DatetimeIndex(test["date"]).weekday
    pairs = zip(test["site"], weekdays, strict=True)
    return pd.Series(
        [last.get((s, w), site_last.get(s, 0.0)) for s, w in pairs],
        index=test.index,
        dtype=float,
    )


def rolling_origin_backtest(
    history: pd.DataFrame,
    model_factories: dict[str, Callable[[], object]],
    n_folds: int = 8,
    horizon: int = 28,
    calendar: OperatingCalendar | None = None,
    weather: pd.DataFrame | None = None,
    include_naive: bool = True,
) -> pd.DataFrame:
    """Backtest one or more models with an expanding training window.

    Parameters
    ----------
    history:
        Canonical (date, site, count) frame.
    model_factories:
        ``{name: factory}`` where each factory returns an *unfitted* object
        with ``fit(history, calendar=, weather=)`` and
        ``predict(dates, sites=, weather=)`` (e.g. ``DemandForecaster``).
    n_folds, horizon:
        ``n_folds`` contiguous test windows of ``horizon`` days each, ending
        at the last date in the history.

    Returns
    -------
    Long frame with columns [model, fold, test_start, test_end, n_days,
    rmse, mae, rmsle, under_provision_rate, mean_shortfall, mean_surplus],
    one row per (model, fold). Aggregate with :func:`summary_table`.
    """
    history = history.sort_values(["site", "date"]).reset_index(drop=True)
    last = history["date"].max()
    calendar = calendar or OperatingCalendar.infer(history)

    rows = []
    for fold in range(n_folds):
        test_end = last - pd.Timedelta(days=horizon * fold)
        test_start = test_end - pd.Timedelta(days=horizon - 1)
        train = history[history["date"] < test_start]
        test = history[(history["date"] >= test_start) & (history["date"] <= test_end)]
        if train.empty or test.empty:
            raise ValueError(
                f"fold {fold}: not enough history for {n_folds} folds x {horizon} days"
            )
        # strict temporal ordering — the whole point of this module
        assert train["date"].max() < test["date"].min()

        fold_models: dict[str, pd.Series] = {}
        if include_naive:
            fold_models["seasonal_naive"] = seasonal_naive_forecast(train, test)
        for name, factory in model_factories.items():
            model = factory()
            model.fit(train, calendar=calendar, weather=weather)
            preds = model.predict(
                pd.date_range(test_start, test_end),
                sites=sorted(test["site"].unique()),
                weather=weather,
            )
            merged = test.merge(preds, on=["date", "site"], how="left")
            fold_models[name] = merged["forecast"].fillna(0.0)

        for name, yhat in fold_models.items():
            m = summarize(test["count"].to_numpy(), yhat.to_numpy())
            rows.append(
                {
                    "model": name,
                    "fold": fold,
                    "test_start": test_start,
                    "test_end": test_end,
                    "n_days": len(test),
                    **m,
                }
            )
    return pd.DataFrame(rows)


def summary_table(results: pd.DataFrame) -> pd.DataFrame:
    """Mean of each metric across folds, one row per model."""
    return results.groupby("model")[METRIC_ORDER].mean().sort_values("rmse").round(3)


def to_markdown(results: pd.DataFrame) -> str:
    """Cross-fold summary as a GitHub markdown table."""
    summary = summary_table(results)
    header = "| model | " + " | ".join(METRIC_ORDER) + " |"
    sep = "|" + "---|" * (len(METRIC_ORDER) + 1)
    lines = [header, sep]
    for model, row in summary.iterrows():
        cells = " | ".join(f"{row[m]:.3f}" for m in METRIC_ORDER)
        lines.append(f"| {model} | {cells} |")
    return "\n".join(lines)
