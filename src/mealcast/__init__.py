"""mealcast: service-demand forecasting for meal programs and food banks."""

from .backtest import rolling_origin_backtest
from .calendars import OperatingCalendar
from .models import DemandForecaster, FixedQuotaModel, classify_sites, make_asymmetric_objective
from .schema import ColumnMapping, load_history

__version__ = "0.1.0"

__all__ = [
    "ColumnMapping",
    "DemandForecaster",
    "FixedQuotaModel",
    "OperatingCalendar",
    "classify_sites",
    "load_history",
    "make_asymmetric_objective",
    "rolling_origin_backtest",
    "__version__",
]
