"""AVWAP slope, curvature, acceleration and regime labels."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional


@dataclass(frozen=True)
class AvwapSlopeSnapshot:
    slope_bps_per_bar: float
    curvature_bps: float
    acceleration_bps: float
    regime: str


class AvwapSlopeTracker:
    """Track AVWAP dynamics over a rolling window (bps per bar)."""

    def __init__(
        self,
        *,
        window: int = 12,
        flat_bps_per_bar: float = 0.15,
        rising_bps_per_bar: float = 0.5,
        accel_bps: float = 0.25,
    ) -> None:
        self.window = max(3, window)
        self.flat_bps_per_bar = flat_bps_per_bar
        self.rising_bps_per_bar = rising_bps_per_bar
        self.accel_bps = accel_bps
        self._values: Deque[float] = deque(maxlen=self.window)
        self._prev_slope: float = 0.0

    def update(self, avwap: Optional[float]) -> Optional[AvwapSlopeSnapshot]:
        if avwap is None or avwap <= 0:
            return None
        self._values.append(float(avwap))
        n = len(self._values)
        if n < 3:
            return None

        first, last = self._values[0], self._values[-1]
        span = max(1, n - 1)
        slope = (last - first) / first * 1e4 / span
        prev = self._prev_slope
        curvature = slope - prev
        acceleration = curvature
        self._prev_slope = slope

        regime = self._classify_regime(slope, acceleration)
        return AvwapSlopeSnapshot(
            slope_bps_per_bar=slope,
            curvature_bps=curvature,
            acceleration_bps=acceleration,
            regime=regime,
        )

    def _classify_regime(self, slope: float, acceleration: float) -> str:
        if abs(slope) <= self.flat_bps_per_bar:
            return "balance"
        if slope >= self.rising_bps_per_bar:
            if acceleration >= self.accel_bps:
                return "accumulation_aggressive"
            return "accumulation"
        if slope <= -self.rising_bps_per_bar:
            if acceleration <= -self.accel_bps:
                return "distribution_aggressive"
            return "distribution"
        if slope > 0:
            return "drift_up"
        return "drift_down"
