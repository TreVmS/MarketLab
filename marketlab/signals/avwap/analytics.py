"""Compose AVWAP analytics features for FeatureSnapshot / backfill."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

from ..side import Side

from .config import AvwapAnalyticsConfig
from .confluence import confluence_from_snapshot
from .deviation import AvwapDeviationTracker
from .positioning import AvwapPositioningTracker
from .resolve import resolve_avwap_reference, AvwapAnchorMode
from .slope import AvwapSlopeTracker


@dataclass
class AvwapAnalyticsEngine:
    """Stateful bar analytics layered on top of multi-anchor AVWAP lines."""

    config: AvwapAnalyticsConfig
    _slope_long: AvwapSlopeTracker
    _slope_short: AvwapSlopeTracker
    _slope_session: AvwapSlopeTracker
    _dev_long: AvwapDeviationTracker
    _dev_short: AvwapDeviationTracker
    _pos_long: AvwapPositioningTracker
    _pos_short: AvwapPositioningTracker

    @classmethod
    def from_config(cls, config: Optional[AvwapAnalyticsConfig] = None) -> "AvwapAnalyticsEngine":
        cfg = config or AvwapAnalyticsConfig()
        return cls(
            config=cfg,
            _slope_long=AvwapSlopeTracker(
                window=cfg.slope_window,
                flat_bps_per_bar=cfg.slope_flat_bps,
                rising_bps_per_bar=cfg.slope_rising_bps,
                accel_bps=cfg.slope_accel_bps,
            ),
            _slope_short=AvwapSlopeTracker(
                window=cfg.slope_window,
                flat_bps_per_bar=cfg.slope_flat_bps,
                rising_bps_per_bar=cfg.slope_rising_bps,
                accel_bps=cfg.slope_accel_bps,
            ),
            _slope_session=AvwapSlopeTracker(
                window=cfg.slope_window,
                flat_bps_per_bar=cfg.slope_flat_bps,
                rising_bps_per_bar=cfg.slope_rising_bps,
                accel_bps=cfg.slope_accel_bps,
            ),
            _dev_long=AvwapDeviationTracker(
                window=cfg.deviation_window, stretch_z=cfg.deviation_stretch_z
            ),
            _dev_short=AvwapDeviationTracker(
                window=cfg.deviation_window, stretch_z=cfg.deviation_stretch_z
            ),
            _pos_long=AvwapPositioningTracker(defense_window=cfg.defense_window),
            _pos_short=AvwapPositioningTracker(defense_window=cfg.defense_window),
        )

    def enrich(
        self,
        *,
        close: float,
        avwap_snap: Mapping[str, object],
        micro: Optional[Mapping[str, float]] = None,
    ) -> Dict[str, Any]:
        micro = micro or {}
        out: Dict[str, Any] = {}

        long_v = avwap_snap.get("avwap_long")
        short_v = avwap_snap.get("avwap_short")
        session_v = avwap_snap.get("avwap_session")
        week_v = avwap_snap.get("avwap_week")
        if week_v is not None:
            out["avwap_week"] = float(week_v)

        anchor_long = str(avwap_snap.get("avwap_long_anchor") or "")
        anchor_short = str(avwap_snap.get("avwap_short_anchor") or "")
        if anchor_long.startswith("liq") and long_v:
            out["avwap_liq"] = float(long_v)
        if anchor_short in ("pump", "liq_short") and short_v:
            out["avwap_impulse"] = float(short_v)

        ref_long = resolve_avwap_reference(avwap_snap, Side.BUY, AvwapAnchorMode.SIDE)
        ref_short = resolve_avwap_reference(avwap_snap, Side.SELL, AvwapAnchorMode.SIDE)

        cvd_z = float(micro.get("cvd_z", 0.0))
        oi_z = float(micro.get("oi_z", 0.0))

        slope_primary = self._slope_long.update(ref_long)
        slope_short = self._slope_short.update(ref_short)
        slope_session = self._slope_session.update(
            float(session_v) if session_v else None
        )

        if slope_primary is None:
            slope_primary = slope_session

        if slope_primary:
            out["avwap_slope_bps"] = slope_primary.slope_bps_per_bar
            out["avwap_curvature_bps"] = slope_primary.curvature_bps
            out["avwap_acceleration_bps"] = slope_primary.acceleration_bps
            out["avwap_slope_regime"] = slope_primary.regime
        if slope_short:
            out["avwap_short_slope_bps"] = slope_short.slope_bps_per_bar
            out["avwap_short_slope_regime"] = slope_short.regime
        if slope_session:
            out["avwap_session_slope_bps"] = slope_session.slope_bps_per_bar

        dev_long = self._dev_long.update(close, ref_long)
        dev_short = self._dev_short.update(close, ref_short)
        if dev_long:
            out["avwap_dev_z"] = dev_long.zscore
            out["avwap_dev_stretched"] = 1.0 if dev_long.stretched else 0.0
            out["avwap_long_dev_z"] = dev_long.zscore
        if dev_short:
            out["avwap_short_dev_z"] = dev_short.zscore

        conf = confluence_from_snapshot(
            {**dict(avwap_snap), **out},
            max_spread_bps=self.config.confluence_bps,
            min_levels=self.config.confluence_min_levels,
        )
        if conf:
            out["avwap_confluence"] = conf.score
            out["avwap_confluence_levels"] = conf.n_levels
            out["avwap_confluence_width_bps"] = conf.cluster_width_bps

        pos_long = self._pos_long.update(
            close, ref_long, cvd_z=cvd_z, oi_z=oi_z, side_bias=1.0
        )
        pos_short = self._pos_short.update(
            close, ref_short, cvd_z=cvd_z, oi_z=oi_z, side_bias=-1.0
        )
        if pos_long:
            out["avwap_reclaim"] = 1.0 if pos_long.reclaim else 0.0
            out["avwap_failed_reclaim"] = 1.0 if pos_long.failed_reclaim else 0.0
            out["avwap_defense_bars"] = float(pos_long.defense_bars)
            out["avwap_absorption"] = pos_long.absorption_score
            out["avwap_oi_support"] = pos_long.oi_support_score
            out["avwap_positioning_bias"] = pos_long.positioning_bias
        if pos_short:
            out["avwap_short_reclaim"] = 1.0 if pos_short.reclaim else 0.0
            out["avwap_short_failed_reclaim"] = 1.0 if pos_short.failed_reclaim else 0.0
            out["avwap_short_positioning_bias"] = pos_short.positioning_bias

        return out
