import pandas as pd

from mealcast.calendars import OperatingCalendar


def test_from_dict_weekdays_and_closures():
    cal = OperatingCalendar.from_dict(
        {"a": {"weekdays": ["Mon", "Wed"], "closures": ["2024-01-03"]}}
    )
    assert cal.is_open("a", "2024-01-01")  # Monday
    assert not cal.is_open("a", "2024-01-02")  # Tuesday, not operating
    assert not cal.is_open("a", "2024-01-03")  # Wednesday but closed
    assert cal.is_open("a", "2024-01-08")  # next Monday


def test_from_dict_accepts_ints():
    cal = OperatingCalendar.from_dict({"a": {"weekdays": [5, 6]}})
    assert cal.operating_weekdays("a") == {5, 6}


def test_infer_recovers_weekdays_and_closures():
    # site open Tue/Thu for 12 weeks, one ad-hoc Thursday closure
    dates = [
        d
        for d in pd.date_range("2024-01-01", periods=12 * 7)
        if d.weekday() in (1, 3) and d != pd.Timestamp("2024-02-01")
    ]
    hist = pd.DataFrame({"date": dates, "site": "a", "count": 10.0})
    cal = OperatingCalendar.infer(hist)
    assert cal.operating_weekdays("a") == {1, 3}
    assert not cal.is_open("a", "2024-02-01")  # inferred ad-hoc closure
    assert cal.is_open("a", "2024-02-06")


def test_open_dates():
    cal = OperatingCalendar.from_dict({"a": {"weekdays": ["Sat"]}})
    got = cal.open_dates("a", "2024-01-01", "2024-01-31")
    assert all(d.weekday() == 5 for d in got)
    assert len(got) == 4


def test_to_dict_roundtrip():
    spec = {"a": {"weekdays": ["Mon", "Fri"], "closures": ["2024-05-01"]}}
    cal = OperatingCalendar.from_dict(spec)
    d = cal.to_dict()
    assert d["a"]["weekdays"] == ["Mon", "Fri"]
    assert d["a"]["closures"] == ["2024-05-01"]
