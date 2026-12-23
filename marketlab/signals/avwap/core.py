"""Anchored VWAP core math (incremental, no full-history rescans)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Optional

PriceMode = Literal["hlc3", "typical", "close"]


def bar_typical_price(
    *,
    high: float,
    low: float,
    close: float,
    mode: PriceMode = "hlc3",
) -> float:
    if mode == "close":
        return close
    if mode == "typical":
        return (high + low + close) / 3.0
    return (high + low + close) / 3.0


@dataclass
class AvwapState:
    """Cumulative AVWAP from a fixed anchor bar (inclusive)."""

    anchor_ts: Optional[datetime] = None
    cum_pv: float = 0.0
    cum_vol: float = 0.0
    price_mode: PriceMode = "hlc3"

    def reset(self, anchor_ts: datetime) -> None:
        self.anchor_ts = anchor_ts
        self.cum_pv = 0.0
        self.cum_vol = 0.0

    @property
    def value(self) -> Optional[float]:
        if self.cum_vol <= 0.0:
            return None
        return self.cum_pv / self.cum_vol

    def update(
        self,
        *,
        ts: datetime,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> Optional[float]:
        vol = max(float(volume), 0.0)
        if vol <= 0.0:
            return self.value
        px = bar_typical_price(high=high, low=low, close=close, mode=self.price_mode)
        self.cum_pv += px * vol
        self.cum_vol += vol
        if self.anchor_ts is None:
            self.anchor_ts = ts
        return self.value


def update_avwap(
    state: AvwapState,
    *,
    ts: datetime,
    high: float,
    low: float,
    close: float,
    volume: float,
) -> Optional[float]:
    return state.update(ts=ts, high=high, low=low, close=close, volume=volume)
