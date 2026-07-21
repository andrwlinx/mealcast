"""Weather enrichment via the Open-Meteo archive API.

Sites within a few kilometres of each other share weather, so we cluster
sites geographically (single-linkage connected components on haversine
distance) and fetch one series per cluster instead of one per site.

All network access goes through an injectable ``requests.Session`` so tests
run fully offline, and ``load_or_fetch`` keeps an incremental CSV cache so
repeated runs don't hammer the (free, keyless) API.
"""

from __future__ import annotations

from math import asin, cos, radians, sin, sqrt
from pathlib import Path

import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
EARTH_RADIUS_KM = 6371.0

# Default "extreme weather" thresholds (daily): very hot, very cold, heavy rain.
HOT_TMAX_C = 33.0
COLD_TMIN_C = -8.0
HEAVY_PRECIP_MM = 22.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres."""
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return EARTH_RADIUS_KM * 2 * asin(sqrt(a))


def cluster_sites(sites: pd.DataFrame, radius_km: float = 8.0) -> pd.DataFrame:
    """Group sites into connected components of pairwise distance <= radius_km.

    ``sites`` needs columns [site, lat, lon]. Returns a copy with a
    ``cluster_id`` column (0-based).
    """
    df = sites.reset_index(drop=True).copy()
    n = len(df)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            d = haversine_km(df.lat[i], df.lon[i], df.lat[j], df.lon[j])
            if d <= radius_km:
                parent[find(i)] = find(j)

    roots = [find(i) for i in range(n)]
    relabel = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    df["cluster_id"] = [relabel[r] for r in roots]
    return df


def fetch_archive(
    lat: float,
    lon: float,
    start: str,
    end: str,
    session: requests.Session | None = None,
    timeout: float = 30.0,
) -> pd.DataFrame:
    """Fetch daily tmax/tmin/precip for one location from Open-Meteo's archive.

    Returns a (date, tmax, tmin, precip) frame. Pass ``session`` to inject a
    mock in tests.
    """
    session = session or requests.Session()
    resp = session.get(
        ARCHIVE_URL,
        params={
            "latitude": lat,
            "longitude": lon,
            "start_date": str(start),
            "end_date": str(end),
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
            "timezone": "auto",
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    daily = resp.json()["daily"]
    return pd.DataFrame(
        {
            "date": pd.to_datetime(daily["time"]),
            "tmax": daily["temperature_2m_max"],
            "tmin": daily["temperature_2m_min"],
            "precip": daily["precipitation_sum"],
        }
    )


def add_extreme_flag(
    weather: pd.DataFrame,
    hot_tmax_c: float = HOT_TMAX_C,
    cold_tmin_c: float = COLD_TMIN_C,
    heavy_precip_mm: float = HEAVY_PRECIP_MM,
) -> pd.DataFrame:
    """Add a binary ``is_extreme_weather`` column."""
    out = weather.copy()
    out["is_extreme_weather"] = (
        (out["tmax"] >= hot_tmax_c)
        | (out["tmin"] <= cold_tmin_c)
        | (out["precip"] >= heavy_precip_mm)
    ).astype(int)
    return out


def get_weather_for_sites(
    sites: pd.DataFrame,
    start: str,
    end: str,
    radius_km: float = 8.0,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch per-site daily weather, one API call per geographic cluster.

    ``sites`` needs [site, lat, lon]. Returns a per-site frame
    (site, date, tmax, tmin, precip, is_extreme_weather) where sites in the
    same cluster share the series fetched at the cluster centroid.
    """
    clustered = cluster_sites(sites, radius_km=radius_km)
    frames = []
    for _, grp in clustered.groupby("cluster_id"):
        wx = fetch_archive(grp["lat"].mean(), grp["lon"].mean(), start, end, session=session)
        wx = add_extreme_flag(wx)
        for site in grp["site"]:
            frames.append(wx.assign(site=site))
    out = pd.concat(frames, ignore_index=True)
    return out[["site", "date", "tmax", "tmin", "precip", "is_extreme_weather"]]


def load_or_fetch(
    cache_path: str | Path,
    sites: pd.DataFrame,
    start: str,
    end: str,
    radius_km: float = 8.0,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Incremental CSV cache around :func:`get_weather_for_sites`.

    If the cache already covers [start, end] for every requested site it is
    served as-is; otherwise the full range is fetched and the cache updated.
    """
    cache_path = Path(cache_path)
    want_start, want_end = pd.Timestamp(start), pd.Timestamp(end)
    if cache_path.exists():
        cached = pd.read_csv(cache_path, parse_dates=["date"])
        covers = all(
            (
                (grp := cached[cached["site"] == s]).shape[0] > 0
                and grp["date"].min() <= want_start
                and grp["date"].max() >= want_end
            )
            for s in sites["site"]
        )
        if covers:
            mask = (cached["date"] >= want_start) & (cached["date"] <= want_end)
            return cached[mask & cached["site"].isin(sites["site"])].reset_index(drop=True)
    fresh = get_weather_for_sites(sites, start, end, radius_km=radius_km, session=session)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fresh.to_csv(cache_path, index=False)
    return fresh
