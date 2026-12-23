"""Online statistics primitives used across services.

Pure Python (no numpy dep on hot path) so policy/risk loops stay cheap.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional


@dataclass
class EwmaStats:
    """Exponentially weighted mean and variance (West's online formulation)."""

    alpha: float
    mean: float = 0.0
    var: float = 0.0
    initialized: bool = False

    def update(self, x: float) -> None:
        if not self.initialized:
            self.mean = x
            self.var = 0.0
            self.initialized = True
            return
        delta = x - self.mean
        self.mean += self.alpha * delta
        self.var = (1.0 - self.alpha) * (self.var + self.alpha * delta * delta)

    @property
    def std(self) -> float:
        return math.sqrt(self.var) if self.var > 0 else 0.0


@dataclass
class RollingWindow:
    """Fixed-size rolling window with O(1) mean/var (Welford-style increment)."""

    size: int
    _buf: Deque[float] = field(default_factory=deque)
    _sum: float = 0.0
    _sum_sq: float = 0.0

    def push(self, x: float) -> None:
        self._buf.append(x)
        self._sum += x
        self._sum_sq += x * x
        if len(self._buf) > self.size:
            old = self._buf.popleft()
            self._sum -= old
            self._sum_sq -= old * old

    def __len__(self) -> int:
        return len(self._buf)

    @property
    def full(self) -> bool:
        return len(self._buf) >= self.size

    @property
    def mean(self) -> float:
        n = len(self._buf)
        return self._sum / n if n else 0.0

    @property
    def var(self) -> float:
        n = len(self._buf)
        if n < 2:
            return 0.0
        m = self._sum / n
        return max(0.0, self._sum_sq / n - m * m)

    @property
    def std(self) -> float:
        return math.sqrt(self.var)

    def last(self) -> Optional[float]:
        return self._buf[-1] if self._buf else None
