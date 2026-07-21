import pandas as pd

from mealcast import synth


def test_deterministic_with_seed():
    h1, s1, w1 = synth.generate(seed=7, start="2023-01-01", end="2023-06-30")
    h2, s2, w2 = synth.generate(seed=7, start="2023-01-01", end="2023-06-30")
    pd.testing.assert_frame_equal(h1, h2)
    pd.testing.assert_frame_equal(s1, s2)
    pd.testing.assert_frame_equal(w1, w2)


def test_shape_and_sites():
    h, s, w = synth.generate(seed=1, start="2023-01-01", end="2023-12-31")
    assert s["site"].nunique() == 8
    assert set(h["site"]) <= set(s["site"])
    assert (s["kind"] == "fixed").sum() == 3
    assert (s["kind"] == "variable").sum() == 5


def test_fixed_sites_have_low_variance():
    h, s, _ = synth.generate(seed=2, start="2023-01-01", end="2023-12-31")
    for site in s.loc[s["kind"] == "fixed", "site"]:
        grp = h[h["site"] == site]["count"]
        assert grp.std() / grp.mean() < 0.05


def test_holidays_closed():
    h, _, _ = synth.generate(seed=3, start="2023-01-01", end="2023-12-31")
    assert not (h["date"] == pd.Timestamp("2023-12-25")).any()


def test_weather_covers_all_site_days():
    h, _, w = synth.generate(seed=4, start="2023-01-01", end="2023-03-31")
    merged = h.merge(w, on=["site", "date"], how="left")
    assert merged["is_extreme_weather"].notna().all()
