"""mealcast quickstart: synthetic data -> train -> 7-day forecast -> backtest.

Run:  python examples/quickstart.py
"""

import pandas as pd

from mealcast import DemandForecaster, synth
from mealcast.backtest import rolling_origin_backtest, to_markdown

# 1. Generate a synthetic 8-site network (or load your own CSV with
#    mealcast.load_history + ColumnMapping).
history, sites, weather = synth.generate(seed=42)
print(f"{len(history)} rows, {history['site'].nunique()} sites")

# 2. Train the hybrid forecaster. The operating calendar is inferred from the
#    history; fixed-quota sites are detected and routed to a rule-based model.
model = DemandForecaster(alpha=0.7)  # quantile 0.7 = deliberate over-provisioning
model.fit(history, weather=weather)
print("site kinds:", model.site_kinds)

# 3. Forecast the next 7 days for every site (closed days forecast 0).
start = history["date"].max() + pd.Timedelta(days=1)
forecast = model.predict(pd.date_range(start, periods=7), weather=weather)
print(forecast.pivot(index="date", columns="site", values="forecast"))

# 4. Honest evaluation: rolling-origin backtest vs a seasonal-naive baseline.
results = rolling_origin_backtest(
    history,
    {"quantile_a0.7": lambda: DemandForecaster(alpha=0.7)},
    n_folds=4,
    horizon=28,
    weather=weather,
)
print(to_markdown(results))
