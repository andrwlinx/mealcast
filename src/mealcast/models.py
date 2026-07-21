"""Forecasting models.

The core is a *hybrid*:

- **Variable-demand sites** share one site-agnostic LightGBM model — lag
  features carry the site identity, so new sites work without retraining.
  The default objective is quantile regression at ``alpha=0.7``: a deliberate
  over-provisioning bias, because running out of food is worse than a modest
  surplus. Alternatively, pass an asymmetric squared-error objective from
  ``make_asymmetric_objective``.
- **Fixed-quota sites** (near-zero variance — contracted deliveries) get a
  rule-based per-site-per-weekday median instead of ML.
- Closed days (per the ``OperatingCalendar``) forecast exactly 0.

Multi-day horizons feed predictions back into the lag state recursively.
"""

from __future__ import annotations

import pickle
from collections.abc import Iterable
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .calendars import OperatingCalendar
from .features import (
    DEFAULT_ROLLING_WINDOW,
    FEATURE_COLUMNS,
    build_prediction_row,
    build_training_frame,
)

DEFAULT_LGBM_PARAMS = {
    "num_leaves": 31,
    "learning_rate": 0.05,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "feature_fraction": 0.8,
    "seed": 0,
    "verbose": -1,
}
DEFAULT_NUM_ROUNDS = 400


class AsymmetricObjective:
    """Squared-error gradient/hessian with different under/over weights.

    Picklable (unlike a closure), so models trained with it can be saved.
    """

    def __init__(self, under_weight: float = 10.0, over_weight: float = 1.0):
        self.under_weight = float(under_weight)
        self.over_weight = float(over_weight)

    def __call__(self, preds, data):
        """LightGBM native objective signature: (preds, train_data) -> (grad, hess).

        ``data`` may be a ``lgb.Dataset`` or a plain array of true labels.
        """
        y_true = data.get_label() if hasattr(data, "get_label") else np.asarray(data, dtype=float)
        y_pred = np.asarray(preds, dtype=float)
        under = y_pred < y_true
        grad = np.where(
            under,
            -2 * self.under_weight * (y_true - y_pred),
            2 * self.over_weight * (y_pred - y_true),
        )
        hess = np.where(under, 2 * self.under_weight, 2 * self.over_weight)
        return grad, hess


def make_asymmetric_objective(under_weight: float = 10.0, over_weight: float = 1.0):
    """LightGBM objective that penalizes under-prediction ``under_weight/over_weight``
    times more than over-prediction. Pass the result as ``objective=`` to
    :class:`DemandForecaster`."""
    return AsymmetricObjective(under_weight, over_weight)


def classify_sites(
    history: pd.DataFrame,
    cv_threshold: float = 0.08,
    min_rows: int = 20,
) -> dict[str, str]:
    """Split sites into ``"fixed"`` (near-constant quota) vs ``"variable"``.

    A site is *fixed* when the coefficient of variation of its counts is below
    ``cv_threshold``. Sites with fewer than ``min_rows`` observations are
    conservatively treated as fixed (not enough signal for ML).
    """
    out: dict[str, str] = {}
    for site, grp in history.groupby("site"):
        counts = grp["count"].to_numpy(dtype=float)
        if len(counts) < min_rows:
            out[site] = "fixed"
            continue
        mean = counts.mean()
        cv = counts.std() / mean if mean > 0 else 0.0
        out[site] = "fixed" if cv < cv_threshold else "variable"
    return out


class FixedQuotaModel:
    """Rule-based forecaster: per-(site, weekday) median, site median fallback."""

    def __init__(self) -> None:
        self._by_day: dict[tuple[str, int], float] = {}
        self._by_site: dict[str, float] = {}

    def fit(self, history: pd.DataFrame) -> FixedQuotaModel:
        df = history.copy()
        df["weekday"] = pd.DatetimeIndex(df["date"]).weekday
        self._by_day = df.groupby(["site", "weekday"])["count"].median().to_dict()
        self._by_site = df.groupby("site")["count"].median().to_dict()
        return self

    def predict_one(self, site: str, date: pd.Timestamp) -> float:
        key = (site, pd.Timestamp(date).weekday())
        if key in self._by_day:
            return float(self._by_day[key])
        return float(self._by_site.get(site, 0.0))


class DemandForecaster:
    """Hybrid site-agnostic demand forecaster.

    Parameters
    ----------
    alpha:
        Quantile level for the default quantile objective. ``0.5`` gives a
        median forecast; ``0.7`` (default) deliberately over-provisions.
    objective:
        Optional custom LightGBM objective (e.g. from
        :func:`make_asymmetric_objective`). Overrides ``alpha``.
    cv_threshold:
        Coefficient-of-variation cutoff for fixed-quota classification.
    rolling_window:
        Window (in open days) for the rolling-mean lag feature.
    lgbm_params:
        Extra/overriding LightGBM parameters.
    """

    def __init__(
        self,
        alpha: float = 0.7,
        objective=None,
        cv_threshold: float = 0.08,
        rolling_window: int = DEFAULT_ROLLING_WINDOW,
        lgbm_params: dict | None = None,
        num_boost_round: int = DEFAULT_NUM_ROUNDS,
    ):
        self.alpha = alpha
        self.objective = objective
        self.cv_threshold = cv_threshold
        self.rolling_window = rolling_window
        self.lgbm_params = dict(DEFAULT_LGBM_PARAMS, **(lgbm_params or {}))
        self.num_boost_round = num_boost_round
        self.calendar: OperatingCalendar | None = None
        self.site_kinds: dict[str, str] = {}
        self._lgbm: lgb.Booster | None = None
        self._fixed = FixedQuotaModel()
        self._records: dict[str, list[tuple[pd.Timestamp, float]]] = {}

    # -------------------------------------------------- fit

    def fit(
        self,
        history: pd.DataFrame,
        calendar: OperatingCalendar | None = None,
        weather: pd.DataFrame | None = None,
    ) -> DemandForecaster:
        """Fit on a canonical (date, site, count) history frame."""
        self.calendar = calendar or OperatingCalendar.infer(history)
        self.site_kinds = classify_sites(history, cv_threshold=self.cv_threshold)

        fixed_sites = {s for s, k in self.site_kinds.items() if k == "fixed"}
        self._fixed.fit(history[history["site"].isin(fixed_sites)])

        variable = history[~history["site"].isin(fixed_sites)]
        if not variable.empty:
            frame = build_training_frame(variable, weather, self.rolling_window)
            params = dict(self.lgbm_params)
            if self.objective is not None:
                params["objective"] = self.objective
            else:
                params["objective"] = "quantile"
                params["alpha"] = self.alpha
            train_set = lgb.Dataset(frame[FEATURE_COLUMNS], label=frame["count"])
            self._lgbm = lgb.train(params, train_set, num_boost_round=self.num_boost_round)

        # seed the recursive lag state with the training history
        self._records = {
            site: list(zip(grp["date"], grp["count"], strict=False))
            for site, grp in history.sort_values("date").groupby("site")
        }
        return self

    # -------------------------------------------------- predict

    def predict(
        self,
        dates: Iterable,
        sites: Iterable[str] | None = None,
        weather: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Forecast every (site, date) pair.

        Closed days forecast 0. Multi-day horizons are handled recursively:
        each day's forecast becomes part of the lag state for later days.
        Returns a (date, site, forecast) frame.
        """
        if self.calendar is None:
            raise RuntimeError("call fit() before predict()")
        date_index = sorted({pd.Timestamp(d).normalize() for d in dates})
        site_list = sorted(sites) if sites is not None else sorted(self.site_kinds)

        wx: dict[tuple[str, pd.Timestamp], int] = {}
        if weather is not None:
            w = weather.copy()
            w["date"] = pd.to_datetime(w["date"]).dt.normalize()
            wx = {(r.site, r.date): int(r.is_extreme_weather) for r in w.itertuples()}

        # work on copies of the lag state so predict() is repeatable
        records = {s: list(self._records.get(s, [])) for s in site_list}
        rows: list[dict] = []
        for date in date_index:
            pending: list[tuple[str, dict]] = []
            for site in site_list:
                if not self.calendar.is_open(site, date):
                    rows.append({"date": date, "site": site, "forecast": 0.0})
                    continue
                if self.site_kinds.get(site) == "fixed":
                    val = self._fixed.predict_one(site, date)
                    rows.append({"date": date, "site": site, "forecast": round(val)})
                    records[site].append((date, val))
                    continue
                feats = build_prediction_row(
                    site,
                    date,
                    records[site],
                    is_extreme_weather=wx.get((site, date), 0),
                    rolling_window=self.rolling_window,
                )
                pending.append((site, feats))
            if pending:
                X = pd.DataFrame([f for _, f in pending])[FEATURE_COLUMNS]
                preds = np.maximum(self._predict_lgbm(X), 0.0)
                for (site, _), val in zip(pending, preds, strict=False):
                    rows.append({"date": date, "site": site, "forecast": round(float(val))})
                    records[site].append((date, float(val)))
        out = pd.DataFrame(rows).sort_values(["site", "date"]).reset_index(drop=True)
        out["forecast"] = out["forecast"].astype(float)
        return out

    def _predict_lgbm(self, X: pd.DataFrame) -> np.ndarray:
        if self._lgbm is None:
            # no variable-demand sites were seen at fit time
            return np.zeros(len(X))
        return self._lgbm.predict(X)

    # -------------------------------------------------- persistence

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> DemandForecaster:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"{path} does not contain a {cls.__name__}")
        return obj
