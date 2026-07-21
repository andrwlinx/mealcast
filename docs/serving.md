# Serving a trained model

mealcast is a library, not a web app — serving is deliberately out of scope.
If you want an HTTP endpoint, ~20 lines of FastAPI around a saved model is all
it takes:

```python
# serve.py — pip install fastapi uvicorn, then: uvicorn serve:app
from datetime import date

import pandas as pd
from fastapi import FastAPI

from mealcast import DemandForecaster

app = FastAPI(title="mealcast")
model = DemandForecaster.load("model.mealcast")


@app.get("/forecast")
def forecast(start: date, days: int = 7, site: str | None = None):
    dates = pd.date_range(pd.Timestamp(start), periods=days)
    sites = [site] if site else None
    preds = model.predict(dates, sites=sites)
    return [
        {"date": str(r.date.date()), "site": r.site, "forecast": r.forecast}
        for r in preds.itertuples()
    ]
```

Notes for production use:

- Retrain on a schedule (nightly/weekly) with fresh actuals, then hot-swap the
  model file; `DemandForecaster.load` is cheap.
- Multi-day forecasts are recursive — predictions feed the lag features — so
  accuracy degrades gracefully with horizon length. Prefer short horizons
  refreshed often over long horizons refreshed rarely.
- If you use weather features, fetch a forecast (or recent archive) frame for
  the prediction window and pass it via `predict(..., weather=...)`; training
  with weather and predicting without it silently degrades the feature.
