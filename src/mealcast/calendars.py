"""Operating calendars: which weekdays each site serves, plus ad-hoc closures.

Meal sites rarely operate seven days a week — a pantry might serve only
Tue/Thu, a kitchen Mon-Fri. Forecasting a closed day as anything but zero
wastes food, and lag features computed across closure gaps are misleading.
``OperatingCalendar`` is the single source of truth for "is this site open
on this date?".
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date as _date

import pandas as pd

WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
_NAME_TO_NUM = {n: i for i, n in enumerate(WEEKDAY_NAMES)}


def _parse_weekday(value: int | str) -> int:
    if isinstance(value, int):
        if not 0 <= value <= 6:
            raise ValueError(f"weekday int must be 0-6 (Mon=0), got {value}")
        return value
    key = value.strip()[:3].title()
    if key not in _NAME_TO_NUM:
        raise ValueError(f"unknown weekday {value!r}")
    return _NAME_TO_NUM[key]


class OperatingCalendar:
    """Per-site operating weekdays and explicit closure dates."""

    def __init__(
        self,
        weekdays: dict[str, set[int]],
        closures: dict[str, set[pd.Timestamp]] | None = None,
    ):
        self._weekdays = {site: set(days) for site, days in weekdays.items()}
        self._closures: dict[str, set[pd.Timestamp]] = {}
        for site, dates in (closures or {}).items():
            self._closures[site] = {pd.Timestamp(d).normalize() for d in dates}

    @classmethod
    def from_dict(cls, spec: dict[str, dict]) -> OperatingCalendar:
        """Build from a spec like::

            {"downtown_kitchen": {"weekdays": ["Mon", "Tue", "Wed"],
                                  "closures": ["2024-12-25"]}}

        Weekdays may be names ("Mon") or ints (0=Monday).
        """
        weekdays: dict[str, set[int]] = {}
        closures: dict[str, set[pd.Timestamp]] = {}
        for site, cfg in spec.items():
            weekdays[site] = {_parse_weekday(w) for w in cfg.get("weekdays", range(7))}
            closures[site] = {pd.Timestamp(d).normalize() for d in cfg.get("closures", [])}
        return cls(weekdays, closures)

    @classmethod
    def infer(cls, history: pd.DataFrame, min_share: float = 0.25) -> OperatingCalendar:
        """Infer operating weekdays from a canonical history frame.

        A weekday counts as "operating" for a site if the site has data on at
        least ``min_share`` of that weekday's occurrences within the site's
        observed date span. Dates on operating weekdays with no data are
        treated as ad-hoc closures.
        """
        weekdays: dict[str, set[int]] = {}
        closures: dict[str, set[pd.Timestamp]] = {}
        for site, grp in history.groupby("site"):
            dates = pd.DatetimeIndex(grp["date"]).normalize()
            span = pd.date_range(dates.min(), dates.max(), freq="D")
            open_days: set[int] = set()
            for wd in range(7):
                total = int((span.weekday == wd).sum())
                seen = int((dates.weekday == wd).sum())
                if total > 0 and seen / total >= min_share:
                    open_days.add(wd)
            weekdays[site] = open_days or set(range(7))
            expected = {d for d in span if d.weekday() in weekdays[site]}
            closures[site] = expected - set(dates)
        return cls(weekdays, closures)

    def sites(self) -> list[str]:
        return sorted(self._weekdays)

    def operating_weekdays(self, site: str) -> set[int]:
        return set(self._weekdays.get(site, set(range(7))))

    def is_open(self, site: str, date: pd.Timestamp | _date | str) -> bool:
        ts = pd.Timestamp(date).normalize()
        if ts.weekday() not in self._weekdays.get(site, set(range(7))):
            return False
        return ts not in self._closures.get(site, set())

    def open_dates(
        self, site: str, start: pd.Timestamp | str, end: pd.Timestamp | str
    ) -> pd.DatetimeIndex:
        """All dates in [start, end] on which the site is open."""
        rng = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize())
        return pd.DatetimeIndex([d for d in rng if self.is_open(site, d)])

    def add_closures(self, site: str, dates: Iterable) -> None:
        self._closures.setdefault(site, set()).update(pd.Timestamp(d).normalize() for d in dates)

    def to_dict(self) -> dict[str, dict]:
        return {
            site: {
                "weekdays": [WEEKDAY_NAMES[d] for d in sorted(days)],
                "closures": sorted(str(d.date()) for d in self._closures.get(site, set())),
            }
            for site, days in self._weekdays.items()
        }
