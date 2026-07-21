"""Seeded synthetic data generator.

Produces a realistic-but-fake multi-site service history so the library can be
demoed, tested, and benchmarked entirely offline. No real program data is
included anywhere in this package.

The generated network has 8 sites:

- 5 *variable-demand* sites with weekday patterns, a month-end surge (benefits
  running out), an extreme-weather attendance drop, a mild trend, and noise.
- 3 *fixed-quota* sites that serve a near-constant contracted amount.

Sites carry synthetic coordinates in two geographic clusters so the weather
clustering utilities have something to chew on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# name, base level, operating weekdays (0=Mon), cluster (0/1), kind
SITE_SPECS = [
    ("downtown_kitchen", 420.0, {0, 1, 2, 3, 4, 5, 6}, 0, "variable"),
    ("north_pantry", 180.0, {0, 1, 2, 3, 4}, 0, "variable"),
    ("riverside_meals", 260.0, {0, 2, 4}, 0, "variable"),
    ("eastside_dining", 140.0, {1, 3}, 1, "variable"),
    ("community_table", 90.0, {0, 1, 2, 3, 4, 5}, 1, "variable"),
    ("harbor_house", 120.0, {0, 1, 2, 3, 4}, 0, "fixed"),
    ("hillcrest_shelter", 75.0, {2}, 1, "fixed"),
    ("southgate_meals", 200.0, {0, 3}, 1, "fixed"),
]

# Synthetic coordinates: two clusters ~40 km apart (fictional locations).
_CLUSTER_CENTERS = [(41.05, -91.20), (41.35, -90.85)]

# Weekday demand multipliers for variable sites (weekends busier for kitchens).
_WEEKDAY_MULT = np.array([1.00, 0.95, 0.98, 1.02, 1.05, 1.18, 1.12])

MONTH_END_DAYS = 5
MONTH_END_BOOST = 0.18
EXTREME_WEATHER_DROP = 0.30
ANNUAL_TREND = 0.04  # +4%/year drift
NOISE_SD_FRAC = 0.13
CLOSURE_RATE = 0.015

FIXED_HOLIDAYS = ["01-01", "07-04", "11-27", "12-25"]  # month-day, closed every year


def _synthetic_weather(
    rng: np.random.Generator, dates: pd.DatetimeIndex, cluster: int
) -> pd.DataFrame:
    """Seasonal sinusoid temperatures + occasional heavy precip, per cluster."""
    doy = dates.dayofyear.to_numpy()
    phase = 2 * np.pi * (doy - 200) / 365.25
    tmax = 17 + 16 * np.cos(phase) + rng.normal(0, 4.5, len(dates)) + cluster * 0.8
    tmin = tmax - (8 + rng.normal(0, 2, len(dates)).clip(-3, 6))
    precip = np.where(rng.random(len(dates)) < 0.28, rng.exponential(7.0, len(dates)), 0.0).round(1)
    is_extreme = ((tmax >= 33) | (tmin <= -8) | (precip >= 22)).astype(int)
    return pd.DataFrame(
        {
            "date": dates,
            "tmax": tmax.round(1),
            "tmin": tmin.round(1),
            "precip": precip,
            "is_extreme_weather": is_extreme,
        }
    )


def generate(
    seed: int = 42,
    start: str = "2023-01-01",
    end: str = "2025-12-31",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate (history, sites, weather) frames.

    Returns
    -------
    history : canonical (date, site, count) frame — closed days are absent.
    sites   : (site, lat, lon, kind) frame with synthetic coordinates.
    weather : (site, date, tmax, tmin, precip, is_extreme_weather) frame.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    n_days = len(dates)
    years_elapsed = (dates - dates[0]).days.to_numpy() / 365.25

    cluster_weather = {c: _synthetic_weather(rng, dates, c) for c in (0, 1)}

    site_rows, history_rows, weather_rows = [], [], []
    for name, base, weekdays, cluster, kind in SITE_SPECS:
        lat0, lon0 = _CLUSTER_CENTERS[cluster]
        site_rows.append(
            {
                "site": name,
                "lat": round(lat0 + rng.normal(0, 0.02), 4),
                "lon": round(lon0 + rng.normal(0, 0.02), 4),
                "kind": kind,
            }
        )
        wx = cluster_weather[cluster]
        weather_rows.append(wx.assign(site=name))

        closed_random = rng.random(n_days) < CLOSURE_RATE
        extreme = wx["is_extreme_weather"].to_numpy()
        noise = rng.normal(0, NOISE_SD_FRAC, n_days)

        for i, d in enumerate(dates):
            if d.weekday() not in weekdays:
                continue
            if f"{d:%m-%d}" in FIXED_HOLIDAYS or closed_random[i]:
                continue
            if kind == "fixed":
                # contracted amount, tiny occasional wobble
                count = base + (rng.integers(-2, 3) if rng.random() < 0.1 else 0)
            else:
                mult = _WEEKDAY_MULT[d.weekday()]
                if (d.days_in_month - d.day) < MONTH_END_DAYS:
                    mult *= 1 + MONTH_END_BOOST
                if extreme[i]:
                    mult *= 1 - EXTREME_WEATHER_DROP
                mult *= 1 + ANNUAL_TREND * years_elapsed[i]
                count = base * mult * (1 + noise[i])
            history_rows.append({"date": d, "site": name, "count": max(0, round(count))})

    history = pd.DataFrame(history_rows).sort_values(["site", "date"]).reset_index(drop=True)
    history["count"] = history["count"].astype(float)
    sites = pd.DataFrame(site_rows)
    weather = pd.concat(weather_rows, ignore_index=True)[
        ["site", "date", "tmax", "tmin", "precip", "is_extreme_weather"]
    ]
    return history, sites, weather
