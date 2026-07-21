import pandas as pd
import pytest

from mealcast.schema import ColumnMapping, load_history


def test_load_history_maps_columns(tmp_path):
    df = pd.DataFrame(
        {
            "Service_Date": ["2024-01-02", "2024-01-01"],
            "Program": ["a", "a"],
            "Meals_Served": [10, 20],
        }
    )
    path = tmp_path / "h.csv"
    df.to_csv(path, index=False)
    out = load_history(
        path, ColumnMapping(date="Service_Date", site="Program", count="Meals_Served")
    )
    assert list(out.columns) == ["date", "site", "count"]
    assert out["date"].is_monotonic_increasing
    assert out["count"].tolist() == [20.0, 10.0]


def test_load_history_sums_duplicates():
    df = pd.DataFrame({"date": ["2024-01-01", "2024-01-01"], "site": ["a", "a"], "count": [5, 7]})
    out = load_history(df)
    assert len(out) == 1
    assert out["count"].iloc[0] == 12


def test_load_history_rejects_negative():
    df = pd.DataFrame({"date": ["2024-01-01"], "site": ["a"], "count": [-1]})
    with pytest.raises(ValueError, match="negative"):
        load_history(df)


def test_load_history_missing_column():
    df = pd.DataFrame({"date": ["2024-01-01"], "site": ["a"]})
    with pytest.raises(ValueError, match="missing columns"):
        load_history(df)
