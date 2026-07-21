"""Command-line interface: ``mealcast synth | train | forecast | backtest``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import synth
from .backtest import rolling_origin_backtest, to_markdown
from .models import DemandForecaster, make_asymmetric_objective
from .schema import ColumnMapping, load_history


def _add_mapping_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--date-col", default="date", help="name of the date column")
    p.add_argument("--site-col", default="site", help="name of the site column")
    p.add_argument("--count-col", default="count", help="name of the count column")


def _mapping(args) -> ColumnMapping:
    return ColumnMapping(date=args.date_col, site=args.site_col, count=args.count_col)


def _read_weather(path: str | None) -> pd.DataFrame | None:
    if not path:
        return None
    return pd.read_csv(path, parse_dates=["date"])


def _parse_model_spec(spec: str) -> tuple[str, DemandForecaster]:
    """Parse 'q0.7' (quantile) or 'asym:10:1' (asymmetric under:over weights)."""
    spec = spec.strip()
    if spec.startswith("q"):
        alpha = float(spec[1:])
        return f"quantile_a{alpha:g}", DemandForecaster(alpha=alpha)
    if spec.startswith("asym"):
        parts = spec.split(":")
        under = float(parts[1]) if len(parts) > 1 else 10.0
        over = float(parts[2]) if len(parts) > 2 else 1.0
        obj = make_asymmetric_objective(under, over)
        return f"asymmetric_{under:g}to{over:g}", DemandForecaster(objective=obj)
    raise ValueError(f"unknown model spec {spec!r} (use e.g. q0.7 or asym:10:1)")


def cmd_synth(args) -> int:
    history, sites, weather = synth.generate(seed=args.seed, start=args.start, end=args.end)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    history.to_csv(out / "history.csv", index=False)
    sites.to_csv(out / "sites.csv", index=False)
    weather.to_csv(out / "weather.csv", index=False)
    print(
        f"wrote {len(history)} history rows for {history['site'].nunique()} sites "
        f"({history['date'].min().date()} to {history['date'].max().date()}) -> {out}/"
    )
    return 0


def cmd_train(args) -> int:
    history = load_history(args.history, _mapping(args))
    if args.asymmetric:
        under, _, over = args.asymmetric.partition(":")
        model = DemandForecaster(
            objective=make_asymmetric_objective(float(under), float(over or 1))
        )
    else:
        model = DemandForecaster(alpha=args.alpha)
    model.fit(history, weather=_read_weather(args.weather))
    model.save(args.out)
    kinds = pd.Series(model.site_kinds)
    print(
        f"trained on {len(history)} rows, {len(kinds)} sites "
        f"({(kinds == 'variable').sum()} variable / {(kinds == 'fixed').sum()} fixed) "
        f"-> {args.out}"
    )
    return 0


def cmd_forecast(args) -> int:
    model = DemandForecaster.load(args.model)
    start = pd.Timestamp(args.start)
    dates = pd.date_range(start, periods=args.days)
    sites = args.sites.split(",") if args.sites else None
    preds = model.predict(dates, sites=sites, weather=_read_weather(args.weather))
    if args.out:
        preds.to_csv(args.out, index=False)
        print(f"wrote {len(preds)} forecasts -> {args.out}")
    else:
        print(preds.to_string(index=False))
    return 0


def cmd_backtest(args) -> int:
    history = load_history(args.history, _mapping(args))
    factories = {}
    for spec in args.models.split(","):
        name, template = _parse_model_spec(spec)
        # bind the parsed config, not the instance, so each fold gets a fresh model
        if template.objective is not None:
            obj = template.objective
            factories[name] = lambda obj=obj: DemandForecaster(objective=obj)
        else:
            alpha = template.alpha
            factories[name] = lambda alpha=alpha: DemandForecaster(alpha=alpha)
    results = rolling_origin_backtest(
        history,
        factories,
        n_folds=args.folds,
        horizon=args.horizon,
        weather=_read_weather(args.weather),
        include_naive=not args.no_naive,
    )
    print(to_markdown(results))
    if args.out:
        results.to_csv(args.out, index=False)
        print(f"\nper-fold results -> {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mealcast",
        description="Service-demand forecasting for meal programs and food banks.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("synth", help="generate a synthetic multi-site dataset")
    p.add_argument("--out", default="demo", help="output directory")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--start", default="2023-01-01")
    p.add_argument("--end", default="2025-12-31")
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("train", help="train a forecaster on a history CSV")
    p.add_argument("--history", required=True)
    p.add_argument("--out", default="model.mealcast", help="model output path")
    p.add_argument("--alpha", type=float, default=0.7, help="quantile level")
    p.add_argument("--asymmetric", help="use asymmetric objective, e.g. 10:1")
    p.add_argument("--weather", help="optional weather CSV (site,date,is_extreme_weather)")
    _add_mapping_flags(p)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("forecast", help="forecast from a saved model")
    p.add_argument("--model", required=True)
    p.add_argument("--start", required=True, help="first forecast date (YYYY-MM-DD)")
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--sites", help="comma-separated site subset")
    p.add_argument("--weather", help="optional weather CSV")
    p.add_argument("--out", help="write CSV instead of printing")
    p.set_defaults(func=cmd_forecast)

    p = sub.add_parser("backtest", help="rolling-origin backtest, markdown summary")
    p.add_argument("--history", required=True)
    p.add_argument("--folds", type=int, default=8)
    p.add_argument("--horizon", type=int, default=28)
    p.add_argument("--models", default="q0.5,q0.7,asym:10:1")
    p.add_argument("--weather", help="optional weather CSV")
    p.add_argument("--no-naive", action="store_true", help="skip seasonal-naive baseline")
    p.add_argument("--out", help="write per-fold CSV")
    _add_mapping_flags(p)
    p.set_defaults(func=cmd_backtest)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
