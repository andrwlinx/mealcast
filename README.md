# mealcast

Service-demand forecasting for meal programs and food banks — quantile /
asymmetric LightGBM, operating calendars, weather enrichment, and
rolling-origin backtesting.

Forecasting "how many meals will we serve tomorrow?" is not a generic
time-series problem:

- **The costs are asymmetric.** Running out of food mid-service is far worse
  than a modest surplus. mealcast's default objective is quantile regression
  at `alpha=0.7` — a deliberate over-provisioning bias — and it also ships an
  asymmetric squared-error objective with configurable under/over weights.
- **Sites have operating calendars.** A pantry open Tue/Thu must forecast 0
  on Wednesday, and its lag features must not treat Tuesday's number as
  "yesterday". mealcast's lags are closed-day-aware.
- **Not every site needs ML.** Sites on fixed contracted quotas (near-zero
  variance) are detected automatically and routed to a rule-based
  per-site-per-weekday median instead.
- **One model serves every site.** Lag features carry site identity, so the
  LightGBM model is site-agnostic — new sites work without retraining.
- **Evaluation must be temporal.** The built-in backtester uses expanding
  rolling-origin folds with recursive multi-step prediction (forecasts feed
  the lag features; test-window actuals are never touched) and always offers
  a seasonal-naive baseline.

## Install

```bash
pip install git+https://github.com/andrwlinx/mealcast
```

Python 3.10+. Depends on pandas, numpy, lightgbm, requests.

## Quickstart

```bash
# generate a synthetic 8-site network (2023-2025, seeded — no real data)
mealcast synth --out demo --seed 42

# train the hybrid forecaster
mealcast train --history demo/history.csv --weather demo/weather.csv --out model.mealcast

# forecast
mealcast forecast --model model.mealcast --start 2026-01-01 --days 5 \
    --sites downtown_kitchen,north_pantry,harbor_house
```

Output of the commands above (real run):

```text
wrote 4704 history rows for 8 sites (2023-01-02 to 2025-12-31) -> demo/
trained on 4704 rows, 8 sites (5 variable / 3 fixed) -> model.mealcast
      date             site  forecast
2026-01-01 downtown_kitchen     483.0
2026-01-02 downtown_kitchen     498.0
2026-01-03 downtown_kitchen     546.0
2026-01-04 downtown_kitchen     540.0
2026-01-05 downtown_kitchen     486.0
2026-01-01     harbor_house     120.0
2026-01-02     harbor_house     120.0
2026-01-03     harbor_house       0.0
2026-01-04     harbor_house       0.0
2026-01-05     harbor_house     120.0
2026-01-01     north_pantry     209.0
2026-01-02     north_pantry     207.0
2026-01-03     north_pantry       0.0
2026-01-04     north_pantry       0.0
2026-01-05     north_pantry     199.0
```

Note the calendar behavior: `harbor_house` (a fixed-quota site, Mon-Fri) and
`north_pantry` (Mon-Fri) forecast 0 on the weekend of Jan 3-4, and the fixed
site gets its rule-based quota of 120 rather than an ML estimate.

Your data doesn't need to be renamed — map columns instead:

```bash
mealcast train --history meals.csv \
    --date-col Service_Date --site-col Program --count-col Meals_Served
```

Or from Python — see [`examples/quickstart.py`](examples/quickstart.py):

```python
import pandas as pd

from mealcast import ColumnMapping, DemandForecaster, load_history

history = load_history("meals.csv", ColumnMapping(date="Service_Date",
                                                  site="Program",
                                                  count="Meals_Served"))
model = DemandForecaster(alpha=0.7).fit(history)
forecast = model.predict(pd.date_range("2026-01-01", periods=7))
```

## Does the asymmetric bias actually help?

Run the backtest yourself — everything below is reproducible with two
commands and contains no real program data:

```bash
mealcast synth --out demo --seed 42
mealcast backtest --history demo/history.csv --weather demo/weather.csv \
    --folds 8 --horizon 28 --models q0.5,q0.7,asym:10:1
```

8 expanding-window folds x 28-day horizon over the seeded 2023-2025 synthetic
network (actual output of the command above):

| model | rmse | mae | rmsle | under_provision_rate | mean_shortfall | mean_surplus |
|---|---|---|---|---|---|---|
| quantile_a0.5 | 40.460 | 24.421 | 0.145 | 0.442 | 15.282 | 9.139 |
| quantile_a0.7 | 44.290 | 28.159 | 0.180 | 0.264 | 7.170 | 20.989 |
| asymmetric_10to1 | 52.270 | 34.733 | 0.221 | 0.198 | 5.712 | 29.021 |
| seasonal_naive | 66.777 | 39.810 | 0.236 | 0.412 | 21.087 | 18.722 |

This is the core trade the library is built around: moving from the median
(`q0.5`) to `q0.7` costs ~9% RMSE but cuts the under-provision rate from 44%
to 26% and halves the mean shortfall (15.3 → 7.2 meals/day); the 10:1
asymmetric objective pushes further (20% under-provision, 5.7 shortfall) at a
larger accuracy cost. You pick the point on that curve; the metrics make the
trade visible instead of hiding it inside RMSE.

Weather features earn their keep too: the same `q0.7` backtest without the
weather frame degrades from 44.3 to 52.8 RMSE (28.2 → 33.7 MAE) — the
synthetic generator includes an extreme-weather attendance drop, and the
model can only see it through the `is_extreme_weather` feature.

## Weather enrichment

```python
from mealcast import weather

sites = pd.DataFrame({"site": [...], "lat": [...], "lon": [...]})
wx = weather.load_or_fetch("weather_cache.csv", sites,
                           start="2023-01-01", end="2025-12-31")
model.fit(history, weather=wx)
```

Sites are clustered geographically (haversine connected components, default
8 km) so one [Open-Meteo](https://open-meteo.com/) archive call covers each
cluster, results are cached to CSV, and a binary `is_extreme_weather` flag
(very hot / very cold / heavy precipitation) feeds the model. The HTTP
session is injectable, so tests run fully offline.

## Case study

mealcast generalizes a production system the author built for a multi-site
community meal program serving roughly 12,000 meals per week. On that
program's private operational data, the deployed model
measured RMSE 49.5 / MAE 21.9 / RMSLE 0.29. Those numbers are cited from the
private deployment — they are **not** reproducible from this repository, and
**all data shipped or generated here is synthetic**.

The library also fixes the weaknesses found while auditing that system:
random train/test splits became rolling-origin backtests, per-site models
became one site-agnostic model, and weather now flows through both training
and prediction.

## API sketch

| module | what it does |
|---|---|
| `mealcast.schema` | `load_history` + `ColumnMapping` → canonical (date, site, count) frame |
| `mealcast.calendars` | `OperatingCalendar` — per-site weekdays + closures, `from_dict`/`infer` |
| `mealcast.features` | closed-day-aware lags, calendar + weather features, leakage-free |
| `mealcast.models` | `DemandForecaster` (hybrid), `FixedQuotaModel`, `make_asymmetric_objective`, `classify_sites` |
| `mealcast.metrics` | rmse/mae/rmsle/pinball + under/over-provision rates, shortfall/surplus |
| `mealcast.backtest` | `rolling_origin_backtest`, seasonal-naive baseline, markdown summaries |
| `mealcast.weather` | Open-Meteo client, site clustering, extreme-weather flag, CSV cache |
| `mealcast.synth` | seeded 8-site synthetic generator used throughout the docs |

Serving is out of scope by design; a 20-line FastAPI recipe lives in
[`docs/serving.md`](docs/serving.md).

## Development

```bash
pip install -e ".[dev]"
pytest          # 57 offline tests, no network
ruff check . && ruff format --check .
```

## License

MIT
