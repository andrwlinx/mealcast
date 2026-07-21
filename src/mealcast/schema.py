"""Canonical data schema and loading.

mealcast works on a canonical long-format history frame with three columns:

- ``date``  (datetime64, normalized to midnight)
- ``site``  (str) — a site/program identifier
- ``count`` (float) — units served that day (meals, boxes, visits, ...)

``load_history`` maps arbitrary column names onto that schema so the rest of
the library never has to know what your columns are called.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

CANONICAL_COLUMNS = ["date", "site", "count"]


@dataclass(frozen=True)
class ColumnMapping:
    """Maps your column names onto the canonical (date, site, count) schema."""

    date: str = "date"
    site: str = "site"
    count: str = "count"


def load_history(
    source: str | Path | pd.DataFrame,
    mapping: ColumnMapping | None = None,
) -> pd.DataFrame:
    """Load a service history into the canonical schema.

    Parameters
    ----------
    source:
        A CSV path or an existing DataFrame.
    mapping:
        Column mapping; defaults to columns already named date/site/count.

    Returns
    -------
    DataFrame with columns [date, site, count], one row per (site, date),
    sorted by (site, date). Negative counts raise; duplicate (site, date)
    rows are summed (multiple services on one day at one site).
    """
    mapping = mapping or ColumnMapping()

    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        df = pd.read_csv(source)

    missing = [c for c in (mapping.date, mapping.site, mapping.count) if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns {missing}; available: {list(df.columns)}")

    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df[mapping.date]).dt.normalize(),
            "site": df[mapping.site].astype(str),
            "count": pd.to_numeric(df[mapping.count]),
        }
    )
    if out["count"].isna().any():
        out = out.dropna(subset=["count"])
    if (out["count"] < 0).any():
        raise ValueError("negative counts found; clean your data first")

    out = (
        out.groupby(["site", "date"], as_index=False)["count"]
        .sum()
        .sort_values(["site", "date"])
        .reset_index(drop=True)
    )
    return out[CANONICAL_COLUMNS]
