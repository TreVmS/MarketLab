"""Price deviation from AVWAP vs rolling dispersion (z-score)."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional


@dataclass(frozen=True)
class AvwapDeviationSnapshot:
    deviation: float
    zscore: float
    stretched: bool


class AvwapDeviationTracker:
    """z = (close - avwap) / std(close - avwap) over window."""

    def __init__(self, *, window: int = 48, stretch_z: float = 2.0) -> None:
        self.window = max(10, window)
        self.stretch_z = stretch_z
        self._residuals: Deque[float] = deque(maxlen=self.window)

    def update(self, close: float, avwap: Optional[float]) -> Optional[AvwapDeviationSnapshot]:
        if avwap is None or avwap <= 0 or close <= 0:
            return None
        dev = close - avwap
        self._residuals.append(dev)
        n = len(self._residuals)
        if n < max(10, self.window // 2):
            return None
        mean = sum(self._residuals) / n
        var = sum((x - mean) ** 2 for x in self._residuals) / n
        std = math.sqrt(var) if var > 1e-18 else 0.0
        z = (dev - mean) / std if std > 1e-12 else 0.0
        return AvwapDeviationSnapshot(
            deviation=dev,
            zscore=z,
            stretched=abs(z) >= self.stretch_z,
        )
