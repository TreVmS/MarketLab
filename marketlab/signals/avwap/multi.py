"""Multi-anchor AVWAP: session + long (swing low / long liq) + short (swing high / pump)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Tuple

from .config import AvwapConfig
from .core import AvwapState
from .liq import liquidation_totals
from .session import SessionAvwapTracker


@dataclass
class OhlcvBar:
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    longs_liq_usd: float = 0.0
    shorts_liq_usd: float = 0.0
    liq_total_usd: float = 0.0


class MultiAnchorAvwapTracker:
    """Maintains separate AVWAP lines for long and short execution context."""

    def __init__(self, config: Optional[AvwapConfig] = None) -> None:
        self.config = config or AvwapConfig()
        self._session = SessionAvwapTracker(price_mode=self.config.price_mode)
        self._long = AvwapState(price_mode=self.config.price_mode)
        self._short = AvwapState(price_mode=self.config.price_mode)
        self._bars: Deque[OhlcvBar] = deque(maxlen=self.config.max_bars)
        self._vol_buf: Deque[float] = deque(maxlen=self.config.vol_ma_window)
        self._long_anchor_type: str = "init"
        self._short_anchor_type: str = "init"
        self._week: AvwapState = AvwapState(price_mode=self.config.price_mode)
        self._week_id: Optional[Tuple[int, int]] = None

    def update(
        self,
        *,
        ts: datetime,
        open_: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        liquidation_summary: Any = None,
    ) -> Dict[str, Optional[float]]:
        longs_liq, shorts_liq, liq_total = liquidation_totals(liquidation_summary)
        bar = OhlcvBar(
            ts=ts,
            open=open_,
            high=high,
            low=low,
            close=close,
            volume=volume,
            longs_liq_usd=longs_liq,
            shorts_liq_usd=shorts_liq,
            liq_total_usd=liq_total,
        )
        self._bars.append(bar)
        self._vol_buf.append(max(volume, 0.0))

        session_v: Optional[float] = None
        if self.config.enable_session:
            session_v = self._session.update(
                ts=ts, high=high, low=low, close=close, volume=volume
            )
        week_v: Optional[float] = None
        if self.config.enable_weekly:
            week_v = self._update_week(ts, high, low, close, volume)

        long_rebuilt = False
        short_rebuilt = False
        if self._long.anchor_ts is None:
            self._rebuild_line(self._long, 0, anchor_type="init", long_line=True)
            long_rebuilt = True
        if self._short.anchor_ts is None:
            self._rebuild_line(self._short, 0, anchor_type="init", long_line=False)
            short_rebuilt = True

        ev_l, ev_s = self._apply_event_anchors(bar)
        long_rebuilt = long_rebuilt or ev_l
        short_rebuilt = short_rebuilt or ev_s
        sl, sh = self._apply_swing_anchors()
        long_rebuilt = long_rebuilt or sl
        short_rebuilt = short_rebuilt or sh

        if not long_rebuilt and self._long.anchor_ts is not None:
            self._long.update(
                ts=bar.ts,
                high=bar.high,
                low=bar.low,
                close=bar.close,
                volume=bar.volume,
            )
        if not short_rebuilt and self._short.anchor_ts is not None:
            self._short.update(
                ts=bar.ts,
                high=bar.high,
                low=bar.low,
                close=bar.close,
                volume=bar.volume,
            )

        out: Dict[str, Optional[float]] = {
            "avwap_long": self._long.value,
            "avwap_short": self._short.value,
            "avwap_long_anchor": self._long_anchor_type,
            "avwap_short_anchor": self._short_anchor_type,
        }
        if session_v is not None:
            out["avwap_session"] = session_v
        if week_v is not None:
            out["avwap_week"] = week_v
        # Legacy single key: side-agnostic session reference for dashboards.
        out["avwap"] = session_v if session_v is not None else self._long.value
        return out

    def _iso_week(self, ts: datetime) -> Tuple[int, int]:
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        cal = ts.astimezone(timezone.utc).isocalendar()
        return (int(cal.year), int(cal.week))

    def _update_week(
        self,
        ts: datetime,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> Optional[float]:
        wid = self._iso_week(ts)
        if self._week_id is None or wid != self._week_id:
            self._week_id = wid
            self._week.reset(ts)
        return self._week.update(
            ts=ts, high=high, low=low, close=close, volume=volume
        )

    def _rebuild_line(
        self,
        state: AvwapState,
        start_idx: int,
        *,
        anchor_type: str,
        long_line: bool = True,
    ) -> None:
        bars = list(self._bars)
        if start_idx < 0 or start_idx >= len(bars):
            return
        state.reset(bars[start_idx].ts)
        for b in bars[start_idx:]:
            state.update(
                ts=b.ts,
                high=b.high,
                low=b.low,
                close=b.close,
                volume=b.volume,
            )
        if long_line:
            self._long_anchor_type = anchor_type
        else:
            self._short_anchor_type = anchor_type

    def _apply_event_anchors(self, bar: OhlcvBar) -> tuple[bool, bool]:
        cfg = self.config
        idx = len(self._bars) - 1
        long_rebuilt = False
        short_rebuilt = False

        if bar.longs_liq_usd >= cfg.liq_long_usd_min:
            self._rebuild_line(self._long, idx, anchor_type="liq_long", long_line=True)
            long_rebuilt = True

        if cfg.liq_reanchor_on_short_squeeze and bar.shorts_liq_usd >= cfg.liq_short_usd_min:
            self._rebuild_line(self._short, idx, anchor_type="liq_short", long_line=False)
            short_rebuilt = True

        vol_ma = sum(self._vol_buf) / len(self._vol_buf) if self._vol_buf else 0.0
        if bar.open > 0 and vol_ma > 0:
            ret_bps = (bar.close - bar.open) / bar.open * 1e4
            vol_ratio = bar.volume / vol_ma if vol_ma > 0 else 0.0
            if ret_bps >= cfg.pump_ret_min_bps and vol_ratio >= cfg.pump_vol_ratio_min:
                self._rebuild_line(self._short, idx, anchor_type="pump", long_line=False)
                short_rebuilt = True
        return long_rebuilt, short_rebuilt

    def _apply_swing_anchors(self) -> tuple[bool, bool]:
        long_rebuilt = False
        short_rebuilt = False
        low_idx = self._confirmed_pivot_low_idx()
        if low_idx is not None:
            self._rebuild_line(self._long, low_idx, anchor_type="swing_low", long_line=True)
            long_rebuilt = True
        high_idx = self._confirmed_pivot_high_idx()
        if high_idx is not None:
            self._rebuild_line(self._short, high_idx, anchor_type="swing_high", long_line=False)
            short_rebuilt = True
        return long_rebuilt, short_rebuilt

    def _confirmed_pivot_low_idx(self) -> Optional[int]:
        c = self.config.swing_confirm_bars
        L = self.config.swing_lookback
        n = len(self._bars)
        if n < L + c + 1:
            return None
        p = n - 1 - c
        bars = list(self._bars)
        pivot_low = bars[p].low
        for i in range(p - L, p + c + 1):
            if i == p:
                continue
            if i < 0 or i >= n:
                continue
            if bars[i].low < pivot_low:
                return None
        return p

    def _confirmed_pivot_high_idx(self) -> Optional[int]:
        c = self.config.swing_confirm_bars
        L = self.config.swing_lookback
        n = len(self._bars)
        if n < L + c + 1:
            return None
        p = n - 1 - c
        bars = list(self._bars)
        pivot_high = bars[p].high
        for i in range(p - L, p + c + 1):
            if i == p:
                continue
            if i < 0 or i >= n:
                continue
            if bars[i].high > pivot_high:
                return None
        return p


def compute_avwap_multi_series(
    candles: List[Dict[str, Any]],
    config: Optional[AvwapConfig] = None,
) -> List[Dict[str, Any]]:
    """Backfill/replay-safe bar-by-bar AVWAP (no look-ahead on swings)."""
    tracker = MultiAnchorAvwapTracker(config=config)
    rows: List[Dict[str, Any]] = []
    for candle in candles:
        ts = candle["ts_open"]
        o = float(candle.get("open") or candle["close"])
        h = float(candle["high"])
        l = float(candle["low"])
        c = float(candle["close"])
        v = float(candle.get("volume") or 0.0)
        if v <= 0:
            continue
        snap = tracker.update(
            ts=ts,
            open_=o,
            high=h,
            low=l,
            close=c,
            volume=v,
            liquidation_summary=candle.get("liquidation_summary"),
        )
        if snap.get("avwap_long") is None and snap.get("avwap_short") is None:
            continue
        dist_long = (
            (c - snap["avwap_long"]) / snap["avwap_long"] * 1e4
            if snap.get("avwap_long")
            else None
        )
        dist_short = (
            (c - snap["avwap_short"]) / snap["avwap_short"] * 1e4
            if snap.get("avwap_short")
            else None
        )
        rows.append(
            {
                "ts_open": ts,
                "avwap_long": snap.get("avwap_long"),
                "avwap_short": snap.get("avwap_short"),
                "avwap_session": snap.get("avwap_session"),
                "avwap_long_anchor": snap.get("avwap_long_anchor"),
                "avwap_short_anchor": snap.get("avwap_short_anchor"),
                "avwap_long_dist_bps": dist_long,
                "avwap_short_dist_bps": dist_short,
            }
        )
    return rows
