"""Smart-money style positioning signals around AVWAP."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class AvwapPositioningSnapshot:
    above_avwap: bool
    reclaim: bool
    failed_reclaim: bool
    defense_bars: int
    absorption_score: float
    oi_support_score: float
    positioning_bias: float


class AvwapPositioningTracker:
    """Bar-level reclaim / defense / microstructure alignment vs AVWAP."""

    def __init__(self, *, defense_window: int = 5) -> None:
        self.defense_window = max(2, defense_window)
        self._prev_above: Optional[bool] = None
        self._defense_streak: int = 0
        self._pending_reclaim: bool = False

    def update(
        self,
        close: float,
        avwap: Optional[float],
        *,
        cvd_z: float = 0.0,
        oi_z: float = 0.0,
        side_bias: float = 1.0,
    ) -> Optional[AvwapPositioningSnapshot]:
        if avwap is None or avwap <= 0:
            return None

        above = close >= avwap
        reclaim = False
        failed = False

        if self._prev_above is not None:
            if not self._prev_above and above:
                reclaim = True
                self._pending_reclaim = True
            elif self._prev_above and not above and self._pending_reclaim:
                failed = True
                self._pending_reclaim = False
            elif above:
                self._pending_reclaim = False

        if above:
            self._defense_streak = min(self.defense_window, self._defense_streak + 1)
        else:
            self._defense_streak = 0

        self._prev_above = above

        dist_bps = (close - avwap) / avwap * 1e4
        absorption = 0.0
        if above and cvd_z * side_bias > 0.3:
            absorption = min(1.0, abs(cvd_z) / 3.0)
        elif not above and cvd_z * side_bias < -0.3:
            absorption = min(1.0, abs(cvd_z) / 3.0)

        oi_support = 0.0
        if above and oi_z > 0.2:
            oi_support = min(1.0, oi_z / 3.0)
        elif not above and oi_z < -0.2:
            oi_support = min(1.0, abs(oi_z) / 3.0)

        bias = 0.0
        if reclaim:
            bias += 0.35 * side_bias
        if failed:
            bias -= 0.4 * side_bias
        bias += 0.15 * absorption * side_bias
        bias += 0.1 * oi_support * side_bias
        bias += 0.05 * min(self._defense_streak, self.defense_window) * side_bias
        if abs(dist_bps) < 5.0:
            bias += 0.1 * side_bias

        return AvwapPositioningSnapshot(
            above_avwap=above,
            reclaim=reclaim,
            failed_reclaim=failed,
            defense_bars=self._defense_streak,
            absorption_score=absorption,
            oi_support_score=oi_support,
            positioning_bias=max(-1.0, min(1.0, bias)),
        )
