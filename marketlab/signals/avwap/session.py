"""UTC session (daily) anchored VWAP tracker."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Optional

from .core import AvwapState, PriceMode


def _utc_date(ts: datetime) -> date:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc).date()


@dataclass
class SessionAvwapTracker:
    """Resets anchor at each UTC calendar day open (first bar of the day)."""

    price_mode: PriceMode = "hlc3"
    _session_date: Optional[date] = field(default=None, repr=False)
    _state: AvwapState = field(default_factory=AvwapState)

    def __post_init__(self) -> None:
        self._state.price_mode = self.price_mode

    @property
    def anchor_ts(self) -> Optional[datetime]:
        return self._state.anchor_ts

    @property
    def value(self) -> Optional[float]:
        return self._state.value

    def update(
        self,
        *,
        ts: datetime,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> Optional[float]:
        d = _utc_date(ts)
        if self._session_date is None or d != self._session_date:
            self._session_date = d
            self._state.reset(ts)
        return self._state.update(
            ts=ts, high=high, low=low, close=close, volume=volume
        )
