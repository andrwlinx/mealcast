import pandas as pd
import pytest

from mealcast import weather as wx


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class FakeSession:
    """Offline stand-in for requests.Session."""

    def __init__(self):
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        days = pd.date_range(params["start_date"], params["end_date"])
        return FakeResponse(
            {
                "daily": {
                    "time": [d.strftime("%Y-%m-%d") for d in days],
                    "temperature_2m_max": [35.0] + [20.0] * (len(days) - 1),
                    "temperature_2m_min": [10.0] * len(days),
                    "precipitation_sum": [0.0] * (len(days) - 1) + [30.0],
                }
            }
        )


def test_haversine_known_distance():
    # one degree of latitude is ~111 km
    assert wx.haversine_km(40.0, -75.0, 41.0, -75.0) == pytest.approx(111.2, rel=0.01)
    assert wx.haversine_km(40.0, -75.0, 40.0, -75.0) == 0.0


def test_cluster_sites_two_groups():
    sites = pd.DataFrame(
        {
            "site": ["a", "b", "c"],
            "lat": [40.00, 40.01, 41.00],
            "lon": [-75.00, -75.01, -75.00],
        }
    )
    out = wx.cluster_sites(sites, radius_km=8.0)
    assert (
        out.loc[out["site"] == "a", "cluster_id"].iloc[0]
        == out.loc[out["site"] == "b", "cluster_id"].iloc[0]
    )
    assert out["cluster_id"].nunique() == 2


def test_fetch_archive_uses_injected_session():
    session = FakeSession()
    df = wx.fetch_archive(40.0, -75.0, "2024-01-01", "2024-01-03", session=session)
    assert len(session.calls) == 1
    assert list(df.columns) == ["date", "tmax", "tmin", "precip"]
    assert len(df) == 3


def test_add_extreme_flag_thresholds():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=4),
            "tmax": [34.0, 20.0, 20.0, 20.0],
            "tmin": [10.0, -9.0, 10.0, 10.0],
            "precip": [0.0, 0.0, 25.0, 0.0],
        }
    )
    out = wx.add_extreme_flag(df)
    assert out["is_extreme_weather"].tolist() == [1, 1, 1, 0]


def test_get_weather_for_sites_one_call_per_cluster():
    sites = pd.DataFrame(
        {
            "site": ["a", "b", "c"],
            "lat": [40.00, 40.01, 41.00],
            "lon": [-75.00, -75.01, -75.00],
        }
    )
    session = FakeSession()
    out = wx.get_weather_for_sites(sites, "2024-01-01", "2024-01-05", session=session)
    assert len(session.calls) == 2  # 2 clusters, not 3 sites
    assert set(out["site"]) == {"a", "b", "c"}
    assert "is_extreme_weather" in out.columns
    # a and b share the cluster series
    a = out[out["site"] == "a"].drop(columns="site").reset_index(drop=True)
    b = out[out["site"] == "b"].drop(columns="site").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_load_or_fetch_serves_cache_without_network(tmp_path):
    sites = pd.DataFrame({"site": ["a"], "lat": [40.0], "lon": [-75.0]})
    cache = tmp_path / "wx.csv"
    s1 = FakeSession()
    first = wx.load_or_fetch(cache, sites, "2024-01-01", "2024-01-10", session=s1)
    assert len(s1.calls) == 1
    assert cache.exists()

    s2 = FakeSession()
    second = wx.load_or_fetch(cache, sites, "2024-01-02", "2024-01-05", session=s2)
    assert len(s2.calls) == 0  # served entirely from cache
    assert second["date"].min() == pd.Timestamp("2024-01-02")
    assert set(second.columns) == set(first.columns)
