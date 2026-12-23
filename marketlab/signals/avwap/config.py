"""AVWAP configuration (env-driven)."""
from __future__ import annotations

from dataclasses import dataclass

from .core import PriceMode








@dataclass(frozen=True)
class AvwapConfig:
    """Anchored VWAP parameters for session + side-specific lines."""

    price_mode: PriceMode = "hlc3"
    enable_session: bool = True
    enable_weekly: bool = True
    swing_lookback: int = 5
    swing_confirm_bars: int = 2
    max_bars: int = 800
    vol_ma_window: int = 20
    # Long line: local swing low and/or long liquidation spike (USD, synthetic input agg).
    liq_long_usd_min: float = 250_000.0
    liq_short_usd_min: float = 250_000.0
    liq_reanchor_on_short_squeeze: bool = True
    # Short line: swing high and/or impulse pump (5m bar).
    pump_ret_min_bps: float = 25.0
    pump_vol_ratio_min: float = 1.8
    # Execution defaults (setup template may override).
    default_zone_bps: float = 8.0
    default_anchor_mode: str = "SIDE"



@dataclass(frozen=True)
class AvwapAnalyticsConfig:
    slope_window: int = 12
    slope_flat_bps: float = 0.15
    slope_rising_bps: float = 0.5
    slope_accel_bps: float = 0.25
    deviation_window: int = 48
    deviation_stretch_z: float = 2.0
    confluence_bps: float = 25.0
    confluence_min_levels: int = 2
    defense_window: int = 5
    enable_weekly: bool = True
