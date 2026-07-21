import pandas as pd
import pytest

from mealcast.cli import main


def test_synth_writes_files(tmp_path, capsys):
    out = tmp_path / "demo"
    assert main(["synth", "--out", str(out), "--seed", "1", "--end", "2023-06-30"]) == 0
    for name in ("history.csv", "sites.csv", "weather.csv"):
        assert (out / name).exists()
    assert "history rows" in capsys.readouterr().out


def test_train_forecast_roundtrip(tmp_path, capsys):
    out = tmp_path / "demo"
    main(["synth", "--out", str(out), "--seed", "1", "--end", "2023-12-31"])
    model_path = tmp_path / "model.mealcast"
    assert (
        main(
            [
                "train",
                "--history",
                str(out / "history.csv"),
                "--weather",
                str(out / "weather.csv"),
                "--out",
                str(model_path),
            ]
        )
        == 0
    )
    assert model_path.exists()
    fc_path = tmp_path / "fc.csv"
    assert (
        main(
            [
                "forecast",
                "--model",
                str(model_path),
                "--start",
                "2024-01-01",
                "--days",
                "7",
                "--out",
                str(fc_path),
            ]
        )
        == 0
    )
    fc = pd.read_csv(fc_path)
    assert set(fc.columns) == {"date", "site", "forecast"}
    assert len(fc) == 7 * 8


def test_train_with_column_mapping(tmp_path):
    out = tmp_path / "demo"
    main(["synth", "--out", str(out), "--seed", "2", "--end", "2023-12-31"])
    df = pd.read_csv(out / "history.csv").rename(
        columns={"date": "When", "site": "Where", "count": "Served"}
    )
    renamed = tmp_path / "renamed.csv"
    df.to_csv(renamed, index=False)
    model_path = tmp_path / "m.mealcast"
    code = main(
        [
            "train",
            "--history",
            str(renamed),
            "--date-col",
            "When",
            "--site-col",
            "Where",
            "--count-col",
            "Served",
            "--out",
            str(model_path),
        ]
    )
    assert code == 0 and model_path.exists()


def test_backtest_prints_markdown(tmp_path, capsys):
    out = tmp_path / "demo"
    main(["synth", "--out", str(out), "--seed", "3", "--end", "2023-12-31"])
    code = main(
        [
            "backtest",
            "--history",
            str(out / "history.csv"),
            "--folds",
            "2",
            "--horizon",
            "14",
            "--models",
            "q0.7",
        ]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "| model |" in printed
    assert "seasonal_naive" in printed
    assert "quantile_a0.7" in printed


def test_bad_model_spec_raises(tmp_path):
    out = tmp_path / "demo"
    main(["synth", "--out", str(out), "--seed", "4", "--end", "2023-06-30"])
    with pytest.raises(ValueError, match="unknown model spec"):
        main(
            [
                "backtest",
                "--history",
                str(out / "history.csv"),
                "--models",
                "bogus",
            ]
        )
