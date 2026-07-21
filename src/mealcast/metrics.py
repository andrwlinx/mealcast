"""Accuracy and provisioning metrics.

Beyond the standard regression metrics, meal programs care about an asymmetric
question: *how often did we under-provision, and by how much?* Running out of
food mid-service is far worse than a modest surplus, so ``summarize`` reports
both sides of the error explicitly.
"""

from __future__ import annotations

import numpy as np


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def rmse(y_true, y_pred) -> float:
    y, p = _arr(y_true), _arr(y_pred)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y_true, y_pred) -> float:
    y, p = _arr(y_true), _arr(y_pred)
    return float(np.mean(np.abs(y - p)))


def rmsle(y_true, y_pred) -> float:
    y, p = _arr(y_true), _arr(y_pred)
    if (y < 0).any() or (p < 0).any():
        raise ValueError("rmsle requires non-negative values")
    return float(np.sqrt(np.mean((np.log1p(y) - np.log1p(p)) ** 2)))


def pinball_loss(y_true, y_pred, alpha: float = 0.5) -> float:
    y, p = _arr(y_true), _arr(y_pred)
    diff = y - p
    return float(np.mean(np.where(diff >= 0, alpha * diff, (alpha - 1) * diff)))


def under_provision_rate(y_true, y_pred) -> float:
    """Fraction of days where the forecast fell short of actual demand."""
    y, p = _arr(y_true), _arr(y_pred)
    return float(np.mean(p < y))


def over_provision_rate(y_true, y_pred) -> float:
    y, p = _arr(y_true), _arr(y_pred)
    return float(np.mean(p > y))


def mean_shortfall(y_true, y_pred) -> float:
    """Average units short per day (0 on days with no shortfall)."""
    y, p = _arr(y_true), _arr(y_pred)
    return float(np.mean(np.maximum(y - p, 0)))


def mean_surplus(y_true, y_pred) -> float:
    """Average units over per day (0 on days with no surplus)."""
    y, p = _arr(y_true), _arr(y_pred)
    return float(np.mean(np.maximum(p - y, 0)))


def summarize(y_true, y_pred) -> dict[str, float]:
    """All metrics in one dict."""
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "rmsle": rmsle(y_true, y_pred),
        "under_provision_rate": under_provision_rate(y_true, y_pred),
        "mean_shortfall": mean_shortfall(y_true, y_pred),
        "mean_surplus": mean_surplus(y_true, y_pred),
    }
